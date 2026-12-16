# note!  no imports here! 
# all job functions need to be self-contained in order to work with the slurmhelper libraries, because with this, the functions are copied into running directories
# if a job function depends on any outside definitions or imports, it will fail with slurmhelper / hpc

#################################################################
##### DETECT (main pipeline) — self-contained for slurmhelper ####
#################################################################
def job_for_process_videos(
    *,
    video_paths=None,
    repo_output_path=None,
    timestamp_format="basler",
    num_threads=1,
    text_root_path=None,
    video_file_type="basler",
    # optional local staging to reduce shared-storage I/O:
    copy_local=False,
    local_cache_dir="/tmp/bb_localcache",
    # robustness knobs (transient shared-storage I/O, e.g. CIFS EIO on symlink):
    max_attempts=3,
    retry_backoff_sec=5.0,
    skip_existing=True,
    failure_list_dir=None,
    shard_tag=None,
):
    """
    Run bb_pipeline.process_video on a list of video paths.

    - Self-contained (safe for slurmhelper).
    - If copy_local=True, each video (and its .txt sidecar if present) is copied
      to `local_cache_dir` before processing, then cleaned up afterwards.
    - Each video is retried up to `max_attempts` times on transient errors; the
      partial/0-byte primary .bbb is cleared between attempts so bb_binary writes
      a clean file (its add() truncates, so there is no duplicate-frame append).
      A video counts as successful only when its primary .bbb exists and is
      non-zero. If any video still fails, the failed source paths are written
      under `failure_list_dir` (default: a `detect_failures` dir *beside* the repo
      root, never inside it) and the function exits non-zero so the k8s/Slurm job
      is marked Failed and retried — mirroring the other chunk runners in this file.
    - If skip_existing=True, a video whose primary .bbb already exists and is
      non-zero is skipped, so a whole-pod retry redoes only the missing ones.
    """
    if not video_paths:
        return True
    if repo_output_path is None:
        raise ValueError("repo_output_path must be provided")

    # Local helpers kept inline so the function remains self-contained.
    import os, shutil, gc, time, errno
    from pathlib import Path

    def _safe_makedirs(p: Path):
        try:
            p.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

    def _default_failure_list_dir(repo_root):
        # Must land beside the bb_binary repo root, never inside it: Repository's
        # directory walk takes min()/max() over every subdirectory and int()-parses
        # the winner, so one non-numeric entry at the root breaks every read.
        # abspath first -- repo_root usually ends in '/', and dirname() of that
        # returns the root itself.
        root = os.path.abspath(repo_root)
        return os.path.join(os.path.dirname(root), "detect_failures")

    def _copy_file(src: Path, dst: Path):
        _safe_makedirs(dst.parent)
        try:
            shutil.copy2(src, dst)
        except Exception:
            # very unlikely fallback
            shutil.copyfile(src, dst)
            try:
                shutil.copystat(src, dst)
            except Exception:
                pass

    def _stage_to_local(src_vid: Path) -> tuple[Path, Path | None]:
        """
        Copy src video and optional .txt sidecar to local_cache_dir.
        Returns (vid_local, txt_local_or_None). On failure, returns originals.
        """
        try:
            rel_parts = src_vid.parts[-3:] if len(src_vid.parts) >= 3 else src_vid.parts
            dst_vid = Path(local_cache_dir, *rel_parts)
            _copy_file(src_vid, dst_vid)

            txt = src_vid.with_suffix(".txt")
            dst_txt = None
            if txt.exists():
                dst_txt = dst_vid.with_suffix(".txt")
                _copy_file(txt, dst_txt)
            return dst_vid, dst_txt
        except Exception:
            return src_vid, (src_vid.with_suffix(".txt") if src_vid.with_suffix(".txt").exists() else None)

    def _cleanup_staged(paths: list[Path | None]):
        for p in paths:
            try:
                if p and p.exists():
                    p.unlink(missing_ok=True)
            except Exception:
                pass
        # best-effort prune a couple levels
        try:
            for child in sorted(Path(local_cache_dir).glob("**/*"), reverse=True):
                if child.is_dir():
                    try:
                        next(child.iterdir())
                    except StopIteration:
                        child.rmdir()
        except Exception:
            pass

    # Build the simple args object expected by pipeline.scripts.bb_pipeline.process_video
    class _Args:
        pass

    args = _Args()
    args.num_threads      = num_threads
    args.timestamp_format = timestamp_format
    args.text_root_path   = text_root_path
    args.progressbar      = False
    args.video_path       = None
    args.video_file_type  = video_file_type
    args.repo_output_path = repo_output_path

    # Import inside the function (slurmhelper-safe)
    from pipeline.scripts.bb_pipeline import process_video
    from bb_binary.parsing import parse_video_fname, get_fname

    def _primary_locator(video_basename):
        """
        (bucket_dir_abs, filename_prefix) locating the PRIMARY .bbb for this video.
        Returns None ONLY when the video filename cannot be parsed.

        Matches on camera id + START second -- never the full start--end stem.
        bb_binary names its output from the ACTUAL frame timestamps
        (Repository.add -> frameContainer.fromTimestamp/toTimestamp), which
        bb_pipeline fills from the .txt sidecar, NOT from the video's filename.
        For a gappy recording (dropped frames) the two ENDs legitimately differ --
        observed in production by +58s and +100s -- and predicting the full stem
        turned those successes into failures that killed the whole indexed job.
        Whole seconds because dt_to_str omits microseconds entirely when they are
        zero. Bucket layout mirrors Repository._path_for_dt (floor(minute/20)*20).

        NOTE: duplicated from src.fileinfo.get_bbb_bucket_and_prefix on purpose --
        this function is copied verbatim by slurmhelper and must not import from
        fileinfo (see the banner at the top of this file). Keep the two in sync.
        NOTE: the bucket width 20 must track Repository.minute_step.
        """
        try:
            import re
            cam_id, start, _end = parse_video_fname(video_basename)
            minute = int(start.minute // 20 * 20)
            bucket = os.path.join(
                repo_output_path,
                f"{start.year}", f"{start.month:02d}", f"{start.day:02d}",
                f"{start.hour:02d}", f"{minute:02d}",
            )
            # get_fname gives "Cam_{id}_{dt_to_str(start)}"; drop ".<us>" and "Z".
            # The "_" after the cam id anchors it, so Cam_1_ can't match Cam_11_.
            return bucket, re.sub(r"(\.\d+)?Z$", "", get_fname(cam_id, start))
        except Exception:
            return None

    def _primary_candidates(locator):
        """Every .bbb in the primary bucket sharing this cam id + start second."""
        if locator is None:
            return []
        import glob as _glob
        bucket, prefix = locator
        try:
            return sorted(_glob.glob(os.path.join(_glob.escape(bucket), prefix + "*.bbb")))
        except Exception:
            return []

    def _find_primary(locator):
        """Path of a written (non-zero) primary .bbb for this video, else None."""
        hits = []
        for cand in _primary_candidates(locator):
            try:
                if os.path.getsize(cand) > 0:
                    hits.append(cand)
            except OSError:
                pass
        if len(hits) > 1:
            print(f"[warn] {len(hits)} non-empty .bbb share this cam+start second; using "
                  f"{os.path.basename(hits[0])}: {[os.path.basename(h) for h in hits]}")
        return hits[0] if hits else None

    def _clear_zero_byte_primaries(locator):
        """
        Drop 0-byte stubs from a prior failed attempt so bb_binary writes clean.
        The stub is named from the CONTENT timestamps too, so this must clear any
        0-byte match -- an exact-name unlink could leave a mis-named stub forever.
        Only ever deletes size==0, and only in the PRIMARY bucket.
        """
        for cand in _primary_candidates(locator):
            try:
                if os.path.getsize(cand) == 0:
                    os.unlink(cand)
            except OSError:
                pass

    _safe_makedirs(Path(local_cache_dir))

    # --- Tolerate cross-boundary symlink failures on shares that can't make
    # symlinks (this CIFS share returns EIO). bb_binary writes a 0-byte primary
    # stub, then creates the redundant cross-boundary bucket entry with
    # os.symlink, then writes the primary content. A raised symlink error would
    # abort the whole video and leave a 0-byte primary. So for .bbb links we
    # swallow the symlink error, remember the (target, link) pair, and after the
    # primary is confirmed non-zero we materialize the cross-boundary entry as a
    # real copy (exactly what check_symlinks_and_fill_in.py would do later). This
    # makes detect self-contained: no separate fill-in pass needed before
    # tracking. Scoped to .bbb so unrelated symlinks are untouched; restored in
    # finally. (See bb_binary Repository._create_file_and_symlinks.)
    _real_symlink = os.symlink
    _deferred_links = []

    def _tolerant_symlink(target, link_path, *a, **k):
        try:
            return _real_symlink(target, link_path, *a, **k)
        except OSError as e:
            if str(link_path).endswith(".bbb"):
                print(f"[symlink-fallback] {type(e).__name__}(errno={e.errno}) on {link_path}; will copy after write")
                _deferred_links.append((os.fspath(target), os.fspath(link_path)))
                return None
            raise

    def _materialize_deferred_links():
        # Create the cross-boundary entries as real copies now that the primary
        # exists and is non-zero. `target` is the (usually relative) link goal.
        for target, link_path in _deferred_links:
            try:
                # A non-zero secondary is already good; a 0-byte one is a stale
                # stub from a prior partial run -> overwrite it rather than skip.
                if os.path.exists(link_path):
                    try:
                        if os.path.getsize(link_path) > 0:
                            continue
                        os.unlink(link_path)
                    except OSError:
                        continue
                real_src = os.path.normpath(os.path.join(os.path.dirname(link_path), target))
                if os.path.getsize(real_src) > 0:
                    _safe_makedirs(Path(link_path).parent)
                    shutil.copy2(real_src, link_path)
            except Exception as e:
                # non-fatal: a later check_symlinks_and_fill_in.py pass can fix it
                print(f"[symlink-fallback] could not copy cross-boundary entry {link_path}: {e}")
        _deferred_links.clear()

    os.symlink = _tolerant_symlink

    total = len(video_paths)
    failures = 0
    failed_sources = []

    try:
        for vp in video_paths:
            src = Path(vp)
            locator = _primary_locator(src.name)

            # Runtime idempotency: skip videos whose primary already exists & is
            # non-zero, so a whole-pod retry redoes only the missing/0-byte ones.
            if skip_existing:
                found = _find_primary(locator)
                if found is not None:
                    print(f"[skip] already done: {src.name} -> {os.path.basename(found)}")
                    continue

            vid_for_proc = src
            staged_txt = None

            try:
                if copy_local:
                    vid_for_proc, staged_txt = _stage_to_local(src)
                args.video_path = str(vid_for_proc)

                for attempt in range(1, int(max_attempts) + 1):
                    _deferred_links.clear()
                    # Clear a partial/0-byte stub from a prior failed attempt so
                    # bb_binary writes a clean file.
                    _clear_zero_byte_primaries(locator)

                    try:
                        process_video(args)
                        # Success requires a real (non-zero) primary on disk. Search
                        # FIRST, so the "unknowable" branch below can only ever mean
                        # "the video filename is unparsable" -- never "we looked and
                        # found nothing".
                        found = _find_primary(locator)
                        if found is not None:
                            print(f"[ok] {src.name} -> {os.path.basename(found)}")
                            _materialize_deferred_links()
                            break
                        if locator is None:
                            print(f"[WARN] {src.name}: could not parse video filename, so the "
                                  f"expected .bbb is unknowable; counting as done without verifying")
                            _materialize_deferred_links()
                            break
                        _bucket, _prefix = locator
                        raise OSError(f"no non-empty .bbb matching {_prefix}*.bbb in {_bucket} "
                                      f"after process_video")
                    except Exception as e:
                        if attempt < int(max_attempts):
                            print(f"[retry] {src.name} attempt {attempt}/{int(max_attempts)} failed ({e}); retrying")
                            if retry_backoff_sec:
                                time.sleep(float(retry_backoff_sec) * attempt)
                        else:
                            raise

            except Exception as e:
                failures += 1
                failed_sources.append(str(src))
                print(f"[WARN] error processing {src}: {e}")
            finally:
                args.video_path = None
                gc.collect()
                # cleanup staged files to avoid filling the node
                if copy_local and vid_for_proc != src:
                    _cleanup_staged([vid_for_proc, staged_txt])
    finally:
        os.symlink = _real_symlink

    print(f"[process_videos] {total - failures}/{total} ok, {failures} failed", flush=True)

    if failures:
        # Durable failure record — pod logs are the only other evidence and they
        # vanish on GC. Never let a write error here mask the non-zero exit.
        try:
            fdir = failure_list_dir or _default_failure_list_dir(repo_output_path)
            _safe_makedirs(Path(fdir))
            idx = os.environ.get("JOB_COMPLETION_INDEX", "x")
            worker = shard_tag or os.getpid()
            fpath = os.path.join(fdir, f"detect_failures_idx{idx}_{worker}_{int(time.time())}.txt")
            with open(fpath, "w") as fh:
                fh.write("\n".join(failed_sources) + "\n")
            print(f"[process_videos] wrote {len(failed_sources)} failures -> {fpath}", flush=True)
        except Exception as e:
            print(f"[process_videos] could not write failure list: {e}", flush=True)
        import sys
        sys.exit(1)

    return True

#################################################################
##### SAVE DETECT 
#################################################################
def job_for_save_detect_chunk(job_args_list):
    """
    Process a list of one-hour detection segments in a single task.
    Each element in job_args_list is a dict of kwargs for save_all_detections.
    """

    # ---- Guard: bb_binary's repo walk int()-parses every directory name ----
    # Repository._get_directory takes min()/max() over *all* subdirectories of the
    # repo root and int()-parses the winner, with no name filter, so one stray
    # non-numeric dir there makes every read raise ValueError. _DIR_FORMAT is
    # all-numeric at every level, so narrowing the walk to digit names is safe.
    try:
        import os as _os
        from bb_binary.repository import Repository as _Repo
        if not getattr(_Repo, "_bbhpc_numeric_dirs", False):
            def _numeric_get_directory(self, selection_fn):
                def directories(dirname):
                    return [_os.path.join(dirname, d) for d in _os.listdir(dirname)
                            if d.isdigit() and _os.path.isdir(_os.path.join(dirname, d))]
                current_dir = self.root_dir
                while True:
                    dirs = directories(current_dir)
                    if not dirs:
                        return current_dir
                    current_dir = selection_fn(dirs)
            _Repo._get_directory = _numeric_get_directory
            _Repo._bbhpc_numeric_dirs = True
    except Exception as e:
        print(f"[save_detect] bb_binary numeric-dir guard not installed: {e}", flush=True)

    def save_all_detections(repo_path, save_path, from_dt, to_dt, cam_id):
        """
        Extract detections from a bb_binary repository, convert them to the desired format,
        and save them to a Parquet file.
    
        Parameters:
        - repo_path: Path to the bb_binary repository.
        - save_path: Directory where the output Parquet file will be saved.
        - from_dt: Start datetime for extraction (datetime object or string in '%Y-%m-%d %H:%M:%S' format).
        - to_dt: End datetime for extraction (datetime object or string in '%Y-%m-%d %H:%M:%S' format).
        - cam_id: Camera ID to filter detections.
        """
    
        import pandas as pd
        import numpy as np
        import os
        import pytz
        from datetime import datetime
        from bb_tracking.data_walker import iterate_bb_binary_repository
        from bb_utils.ids import BeesbookID
        from enum import Enum
        from bb_binary.parsing import get_video_fname

    
        # Important variables
    
    
        # Detection Types (integer).  it was previously set as an 'enum', but this gave problems
        # class DetectionType(Enum):
        # TaggedBee = 'TaggedBee'  ## 1
        # UntaggedBee = 'UntaggedBee'  ## 2
        # BeeOnGlass = 'BeeOnGlass'  ## 3
        # BeeInCell = 'BeeInCell'   ## 4  
    
        DETECTION_COLUMNS = ['timestamp', 'cam_id', 'detection_type', 'x_pixels', 'y_pixels',
                             'orientation_pixels', 'localizer_saliency', 'bee_id', 'bee_id_confidence']

        # Define subfunction to get detections from bb_binary
        def get_detections_from_bb_binary(repository_path, dt_begin, dt_end,
                                          only_tagged_bees=False, cam_id=None,
                                          is_2019_repos=True):
            """
            Return (DataFrame of detections, number of frames read).

            iterate_bb_binary_repository is a plain generator: once it raises, it is
            dead and the next next() is StopIteration. An error therefore cannot be
            skipped per frame -- catching it and continuing used to end the hour
            quietly, and the partial (or empty) result was saved as if complete, which
            the submitters then count as done forever. Any read error is fatal for the
            window instead.
            """
            detections_list = []
            n_frames = 0
            # Use the iterator to get detections from the repository
            iterator = iterate_bb_binary_repository(
                repository_path, dt_begin, dt_end,
                only_tagged_bees=only_tagged_bees,
                cam_id=cam_id,
                is_2019_repos=is_2019_repos
            )
            try:
                for cam_id_iter, frame_id, frame_datetime, frame_detections, frame_kdtree in iterator:
                    n_frames += 1
                    for det in frame_detections:
                        detection_type = det.detection_type.value  # this will be an integer
                        # For tagged bees, get bee_id and confidence
                        if detection_type == 1:
                            # Convert bit probabilities to bits (0 or 1)
                            bits = (np.array(det.bit_probabilities) > 0.5).astype(int)
                            # Create a BeesbookID from bits, and convert to integer ID
                            bee_id = BeesbookID.from_bb_binary(bits).as_ferwar()
                            # Calculate confidence (product of probabilities)
                            bit_probs = np.array(det.bit_probabilities)
                            # this confidence calculation is the same as bb_tracking -> track_generator -> calculate_tracked_bee_id
                            bee_id_confidence = np.prod(np.abs(bit_probs - 0.5) * 2.0)
                        else:
                            bee_id = None
                            bee_id_confidence = None
                        detections_list.append({
                            'timestamp':          det.timestamp,
                            'cam_id':             cam_id_iter,
                            'detection_type':     detection_type,
                            'x_pixels':           det.x_pixels,
                            'y_pixels':           det.y_pixels,
                            'orientation_pixels': det.orientation_pixels,
                            'localizer_saliency': det.localizer_saliency,
                            'bee_id':             bee_id,
                            'bee_id_confidence':  bee_id_confidence
                        })
            except MemoryError:
                raise
            except Exception as e:
                raise RuntimeError(
                    f"bb_binary read failed cam={cam_id} {dt_begin} -> {dt_end} after "
                    f"{n_frames} frames: {type(e).__name__}: {e}"
                ) from e
            # Create a DataFrame from the list of detections
            return pd.DataFrame(detections_list), n_frames
    
        # Define subfunction to convert detections to df_untagged format
        def convert_detections_to_df_untagged(detections_df):
            """
    
            Parameters:
            - detections_df: pandas DataFrame with detection data
    
            Returns:
            - df_untagged: pandas DataFrame in the required format
            """
        
            # Ensure that data types are consistent
            columns_to_numeric = ['cam_id', 'detection_type', 'x_pixels', 'y_pixels', 'orientation_pixels', 'localizer_saliency', 'bee_id', 'bee_id_confidence']        
            
            for col in columns_to_numeric:
                detections_df[col] = pd.to_numeric(detections_df[col], errors='coerce')
    
            return detections_df
    
        # Parse from_dt and to_dt to datetime objects if they are strings
        if isinstance(from_dt, str):
            from_dt = datetime.strptime(from_dt, '%Y-%m-%d %H:%M:%S').replace(tzinfo=pytz.UTC)
        else:
            from_dt = from_dt.astimezone(pytz.UTC)
        if isinstance(to_dt, str):
            to_dt = datetime.strptime(to_dt, '%Y-%m-%d %H:%M:%S').replace(tzinfo=pytz.UTC)
        else:
            to_dt = to_dt.astimezone(pytz.UTC)

        # A repo root that is missing or has no year dirs (e.g. the share is not
        # mounted in the pod) reads as zero frames without any error. Refuse it
        # rather than save an empty hour.
        if not os.path.isdir(repo_path) or not any(d.isdigit() for d in os.listdir(repo_path)):
            raise RuntimeError(f"bb_binary repo root missing or has no year dirs: {repo_path}")

        # ---- Empty-frame patch for scipy.cKDTree (same as tracking) ----
        # Older bb_tracking builds call cKDTree(xy) unconditionally, which raises on a
        # frame with zero detections (lid event, obscured hive) and, now that read
        # errors are fatal, would fail the whole hour. Restored in the finally below.
        import scipy.spatial as _sp_spatial
        _orig_ckdtree = _sp_spatial.cKDTree
        def _ckdtree_empty_safe(data, *a, **kw):
            try:
                n = len(data)
            except TypeError:
                n = -1
            if n == 0:
                return _orig_ckdtree(np.empty((0, 2)), *a, **kw)
            return _orig_ckdtree(data, *a, **kw)
        _sp_spatial.cKDTree = _ckdtree_empty_safe

        try:
            # Get detections from bb_binary
            detections_df, n_frames = get_detections_from_bb_binary(
                repository_path=repo_path,
                dt_begin=from_dt,
                dt_end=to_dt,
                only_tagged_bees=False,
                cam_id=cam_id,
                is_2019_repos=True
            )
        finally:
            _sp_spatial.cKDTree = _orig_ckdtree

        if len(detections_df) > 0:
            # Convert detections to df_untagged format
            df_untagged = convert_detections_to_df_untagged(detections_df)
        else:
            # A clean read with no detections (or no frames inside the window) is a
            # real empty hour. Keep the column schema, so it is distinguishable from
            # the column-less stubs the old error handling wrote.
            print(f"[save_detect] cam={cam_id} {from_dt} -> {to_dt}: {n_frames} frames, "
                  f"0 detections; writing an empty file with schema", flush=True)
            df_untagged = pd.DataFrame({c: pd.Series(dtype='float64') for c in DETECTION_COLUMNS})
            df_untagged['timestamp'] = pd.Series(dtype='datetime64[ns, UTC]')

        # Generate the output filename using the same method as bb_binary
        output_filename = os.path.join(save_path, get_video_fname(cam_id, from_dt, to_dt) + '.parquet')

        # Write to a temp name and rename, so a killed pod never leaves a partial file
        # under the final name. '.parquet.tmp' does not match the '*.parquet' globs of
        # build_outinfo or downstream readers.
        tmp_filename = output_filename + '.tmp'
        try:
            df_untagged.to_parquet(tmp_filename)
            os.replace(tmp_filename, output_filename)
        except BaseException:
            try:
                os.remove(tmp_filename)
            except OSError:
                pass
            raise
        print(f"[save_detect] cam={cam_id} {from_dt} -> {to_dt}: {n_frames} frames, "
              f"{len(df_untagged)} detections -> {output_filename}", flush=True)

    total = len(job_args_list)
    failures = 0
    for i, kw in enumerate(job_args_list, 1):
        try:
            save_all_detections(**kw)
        except MemoryError:
            raise
        except Exception as e:
            # Contain it so one bad hour does not abort the remaining windows in this
            # chunk. Nothing was written for the failed window, so it stays 'missing'
            # (or 'stale') and the next submit schedules it again.
            failures += 1
            import traceback; traceback.print_exc()
            print(f"[save_detect_chunk] window {i}/{total} FAILED cam={kw.get('cam_id')} "
                  f"{kw.get('from_dt')} -> {kw.get('to_dt')}: {e}", flush=True)
    print(f"[save_detect_chunk] done: {total - failures}/{total} ok, {failures} failed", flush=True)
    if failures:
        import sys
        sys.exit(1)
    return True

#################################################################
##### TRACKING
#################################################################
def job_for_tracking_chunk(job_args_list):
    """Process a list of one-hour tracking windows in a single SLURM task.

    Each element of job_args_list is the kwargs dict for one hourly window
    (repo_path, save_path, temp_path, from_dt, to_dt, cam_id). slurmhelper embeds
    ONLY this function's source into the worker script, so the per-window logic
    is defined inline as _track_one to keep this fully self-contained (no reliance
    on bb_hpc being importable in the worker).
    """
    def _track_one(repo_path, save_path, temp_path, from_dt, to_dt, cam_id,
                   untagged=False, tracklet_join_threshold=None, mm_per_pixel=None,
                   tracklet_speed_limit_mm_s=30.0, max_seconds_gap=4.0):
        import bb_tracking.models, bb_tracking.features
        import bb_tracking.repository_tracker
        import os
        import dill
        import shutil
        import tempfile

        if tracklet_join_threshold is None:
            tracklet_join_threshold = 0.4 if untagged else 0.5
        if not 0 <= tracklet_join_threshold <= 1 or (not untagged and tracklet_join_threshold != 0.5):
            raise ValueError("Invalid joining threshold for the selected population")

        # use the same file-name generating function used by bb_binary
        from bb_binary.parsing import get_video_fname

        # ---- Guard: bb_binary's repo walk int()-parses every directory name ----
        # Repository._get_directory takes min()/max() over *all* subdirectories of the
        # repo root and int()-parses the winner's path components, with no name filter.
        # One stray non-numeric dir there (a _detect_failures, a lost+found, an NFS
        # .snapshot) therefore makes every read raise ValueError, before any camera or
        # time-window filtering. _DIR_FORMAT is all-numeric at every level, so narrowing
        # the walk to digit names is safe. Patched on the class, guarded by a marker so
        # repeated windows in a chunk install it once.
        try:
            from bb_binary.repository import Repository as _Repo
            if not getattr(_Repo, "_bbhpc_numeric_dirs", False):
                def _numeric_get_directory(self, selection_fn):
                    def directories(dirname):
                        return [os.path.join(dirname, d) for d in os.listdir(dirname)
                                if d.isdigit() and os.path.isdir(os.path.join(dirname, d))]
                    current_dir = self.root_dir
                    while True:
                        dirs = directories(current_dir)
                        if not dirs:
                            return current_dir
                        current_dir = selection_fn(dirs)
                _Repo._get_directory = _numeric_get_directory
                _Repo._bbhpc_numeric_dirs = True
        except Exception as e:
            print(f"[tracking] bb_binary numeric-dir guard not installed: {e}", flush=True)

        # ---- Compatibility patch for legacy repos with duplicate segments (no symlinks) ----
        # For newer repos this is a no-op (timestamps are already monotonic).
        try:
            import bb_tracking.data_walker as _dw
            _orig_iterate = getattr(_dw, "iterate_bb_binary_repository", None)
        except Exception:
            _orig_iterate = None

        if _orig_iterate is not None:
            from pathlib import Path
            import numpy as _np
            import datetime as _dt
            import pytz as _pytz
            import traceback as _traceback

            def _iter_wrap(repository_path, dt_begin, dt_end, homography_fn=None, **kwargs):
                """
                Wrap the original iterator:
                - De-dup frame containers by (cam_id, first_ts, last_ts)
                - Enforce per-camera strictly increasing frame timestamps (skip non-increasing)
                This safely handles legacy/tape repos where bucket-edge copies exist as real files.
                """
                # Call through to the original generator (note: homography_fn is positional)
                gen = _orig_iterate(repository_path, dt_begin, dt_end, homography_fn, **kwargs)

                last_ts_by_cam = {}
                seen_containers = set()

                def _emit_with_guard(cam_id, frames_buf):
                    nonlocal last_ts_by_cam
                    for (frame_id, frame_dt, frame_detections, frame_kdtree) in frames_buf:
                        ts = frame_dt.timestamp()
                        last = last_ts_by_cam.get(cam_id)
                        if (last is not None) and (ts <= last):
                            continue
                        last_ts_by_cam[cam_id] = ts
                        yield (cam_id, frame_id, frame_dt, frame_detections, frame_kdtree)

                try:
                    buffered = []
                    prev_cam = None
                    prev_frame_id = None

                    while True:
                        try:
                            cam_id_it, frame_id, frame_dt, frame_detections, frame_kdtree = next(gen)
                        except StopIteration:
                            if buffered:
                                first_ts = buffered[0][1].timestamp()
                                last_ts  = buffered[-1][1].timestamp()
                                key = (prev_cam, first_ts, last_ts)
                                if key not in seen_containers:
                                    seen_containers.add(key)
                                    for out in _emit_with_guard(prev_cam, buffered):
                                        yield out
                            break

                        new_container = (
                            prev_cam is None
                            or cam_id_it != prev_cam
                            or (prev_frame_id is not None and frame_id < prev_frame_id)
                        )

                        if new_container and buffered:
                            first_ts = buffered[0][1].timestamp()
                            last_ts  = buffered[-1][1].timestamp()
                            key = (prev_cam, first_ts, last_ts)
                            if key not in seen_containers:
                                seen_containers.add(key)
                                for out in _emit_with_guard(prev_cam, buffered):
                                    yield out
                            buffered = []

                        buffered.append((frame_id, frame_dt, frame_detections, frame_kdtree))
                        prev_cam = cam_id_it
                        prev_frame_id = frame_id

                except Exception as e1:
                    if untagged:
                        # Replaying a partially yielded reader would duplicate frames.
                        # Fail this window so a retry starts with a fresh tracker.
                        raise
                    # Fallback: pass-through with per-frame monotonic guard.
                    # Log every tier: a deterministic failure (e.g. a repo the walk
                    # cannot parse) raises identically in all three, and silence here
                    # makes that look like three unrelated errors.
                    print(f"[_iter_wrap] tier 1 (dedup) failed, retrying pass-through: "
                          f"{type(e1).__name__}: {e1}", flush=True)
                    _traceback.print_exc()
                    last_ts_by_cam = {}
                    try:
                        gen2 = _orig_iterate(repository_path, dt_begin, dt_end, homography_fn, **kwargs)
                        for cam_id_it, frame_id, frame_dt, frame_detections, frame_kdtree in gen2:
                            ts = frame_dt.timestamp()
                            last = last_ts_by_cam.get(cam_id_it)
                            if (last is not None) and (ts <= last):
                                continue
                            last_ts_by_cam[cam_id_it] = ts
                            yield (cam_id_it, frame_id, frame_dt, frame_detections, frame_kdtree)
                    except Exception as e2:
                        # Last resort: yield original without changes. If this raises too,
                        # the error is not transient and propagates to _track_one.
                        print(f"[_iter_wrap] tier 2 (pass-through) failed, retrying raw: "
                              f"{type(e2).__name__}: {e2}", flush=True)
                        _traceback.print_exc()
                        gen3 = _orig_iterate(repository_path, dt_begin, dt_end, homography_fn, **kwargs)
                        for item in gen3:
                            yield item


        # ---- end compatibility patch ----

        # ---- Empty-frame compatibility patch for scipy.cKDTree ----
        # bb_tracking.data_walker.iterate_bb_binary_repository calls
        # scipy.spatial.cKDTree(xy) unconditionally. When a frame has zero
        # detections (briefly obscured hive, lid event, etc.) xy is empty and
        # cKDTree raises ValueError, which terminates the generator. Replace
        # with an empty-tree-aware wrapper so the frame is still yielded but
        # contains no neighbors. Scoped via try/finally further below so the
        # patch is restored when this function returns.
        import numpy as np
        import scipy.spatial as _sp_spatial
        _orig_ckdtree = _sp_spatial.cKDTree
        def _ckdtree_empty_safe(data, *a, **kw):
            try:
                n = len(data)
            except TypeError:
                n = -1
            if n == 0:
                return _orig_ckdtree(np.empty((0, 2)), *a, **kw)
            return _orig_ckdtree(data, *a, **kw)
        # ---- end empty-frame patch ----

        output_filename_tmp = os.path.join(temp_path,get_video_fname(cam_id, from_dt, to_dt)+'.dill.tmp')
        output_filename = os.path.join(save_path,get_video_fname(cam_id, from_dt, to_dt)+'.dill')

        # Both populations use the same detection classification threshold.
        detection_classification_threshold = 0.6

        model_dir = os.getenv('CONDA_PREFIX') + '/pipeline_models'
        detection_model_path = os.path.join(model_dir, 'detection_model_4.json')
        tracklet_model_path = os.path.join(model_dir,'tracklet_model_8.json')
        detection_model = bb_tracking.models.load_xgb_model(detection_model_path)
        tracklet_model = bb_tracking.models.load_xgb_model(tracklet_model_path)

        if untagged and (detection_model is None or tracklet_model is None):
            raise RuntimeError("Could not load tracking models")

        # Both trained models use hive distances in millimetres.
        # Slurm embeds this function. Older job payloads omit the calibration.
        if not all(np.isfinite(v) and v > 0 for v in (tracklet_speed_limit_mm_s, max_seconds_gap)):
            raise ValueError("Tracking speed and gap must be finite and positive")
        if not untagged and (tracklet_speed_limit_mm_s != 30 or max_seconds_gap != 4):
            raise ValueError("Custom speed and gap require untagged tracking")
        if mm_per_pixel is None:
            mm_per_pixel = 432 / 4833
        if not np.isfinite(mm_per_pixel) or mm_per_pixel <= 0:
            raise ValueError("mm_per_pixel must be finite and positive")
        print(f"[tracking] cam={cam_id} mm_per_pixel={mm_per_pixel}", flush=True)
        transform = np.diag([mm_per_pixel, mm_per_pixel, 1.0])

        def homography_fn(cam_id, dt):
            return transform

        detection_kwargs = dict(
            max_distance_per_second = tracklet_speed_limit_mm_s,
            n_features=18,
            detection_feature_fn=bb_tracking.features.get_detection_features,
            detection_cost_fn=lambda features: 1 - detection_model.predict_proba(features)[:, 1],
            max_cost=1.0 - detection_classification_threshold
            )

        tracklet_kwargs = dict(
            max_distance_per_second = tracklet_speed_limit_mm_s * (2 / 3),
            n_features=14,
            max_seconds_gap=max_seconds_gap,
            tracklet_feature_fn=bb_tracking.features.get_track_features,
            tracklet_cost_fn=lambda features: 1 - tracklet_model.predict_proba(features)[:, 1],
            max_cost=1.0 - tracklet_join_threshold
            )

        repo_kwargs = dict(only_tagged_bees=not untagged, fix_negative_timestamps=True)
        if untagged:
            # Only the new population requires the updated reader.
            repo_kwargs.update(only_untagged_bees=True, cam_id=cam_id)
        tracker = bb_tracking.repository_tracker.RepositoryTracker(
            repo_path, dt_begin=from_dt, dt_end=to_dt, cam_ids=(cam_id,),
            tracklet_kwargs=detection_kwargs, track_kwargs=tracklet_kwargs,
            homography_fn=homography_fn,
            repo_kwargs=repo_kwargs, progress_bar=None, use_threading=False,
        )

        frames_read = 0
        detections_read = 0
        if untagged:
            source = tracker.generator
            def counted_frames():
                nonlocal frames_read, detections_read
                for frame in source():
                    if frame[0] == cam_id:
                        frames_read += 1
                        detections_read += len(frame[3])
                    yield frame
            tracker.generator = counted_frames

        # open the output file and write as results are generated
        def process_track(track, cam_id, results_file):
            batch = []
            for det in track.detections:
                batch.append((det.timestamp,
                              det.frame_id,
                              track.id,
                              det.x_pixels, det.y_pixels, det.orientation_pixels,
                              det.detection_index, det.detection_type.value,
                              cam_id, track.bee_id, track.bee_id_confidence))
        
            # Incrementally save the results batch into the .dill file
            dill.dump(batch, results_file)

        success = False
        iterator_error = None
        had_track_error = False
        tracks_written = 0
        if untagged:
            # Publish atomically even if scratch and final storage are different mounts.
            staging = tempfile.TemporaryDirectory(dir=save_path, prefix=".tracking-")
            output_filename_tmp = os.path.join(staging.name, "tracks.dill.tmp")
        if _orig_iterate is not None:
            _dw.iterate_bb_binary_repository = _iter_wrap
        _sp_spatial.cKDTree = _ckdtree_empty_safe
        try:
            with open(output_filename_tmp, "wb") as results_file:
                tracker_iter = iter(tracker)
                track = None

                while True:
                    try:
                        track = next(tracker_iter)
                    except StopIteration:
                        print('reached the end')
                        success = True
                        break
                    except MemoryError:
                        raise
                    except Exception as e:
                        # A generator that raised is dead: calling next() again only
                        # yields StopIteration, which would look like a clean finish.
                        # This is fatal for the window, not a per-track hiccup.
                        iterator_error = e
                        print(f"FATAL iterator error cam={cam_id} {from_dt} -> {to_dt}: "
                              f"{type(e).__name__}: {e}")
                        import traceback; traceback.print_exc()
                        if hasattr(track, 'detections'):
                            for det in track.detections[:5]:
                                try:
                                    print("Det:",
                                          getattr(det, "timestamp", None),
                                          getattr(det, "frame_id", None),
                                          getattr(det, "detection_index", None),
                                          getattr(det, "x_pixels", None),
                                          getattr(det, "y_pixels", None))
                                except Exception:
                                    print("Det:<unprintable>")
                        break
                    try:
                        process_track(track, cam_id, results_file)
                        tracks_written += 1
                    except MemoryError:
                        raise
                    except Exception as e:
                        had_track_error = True
                        print(f"Error processing track {getattr(track, 'id', '?')}: {e}")
                        if hasattr(track, 'timestamps'):
                            print(f"Timestamps: {track.timestamps}")
                        continue
                if untagged:
                    if had_track_error:
                        raise RuntimeError("Failed to serialize one or more untagged tracks")
                    if success and frames_read and not detections_read:
                        dill.dump([], results_file)
            if untagged:
                if not success or os.path.getsize(output_filename_tmp) == 0:
                    raise RuntimeError(f"Incomplete untagged window: frames={frames_read}, "
                                       f"detections={detections_read}, tracks={tracks_written}") from iterator_error
                os.replace(output_filename_tmp, output_filename)
                print(f"untagged tracking done: frames={frames_read} tracks={tracks_written} "
                      f"join={tracklet_join_threshold} speed_mm_s={tracklet_speed_limit_mm_s} "
                      f"gap_s={max_seconds_gap} -> {output_filename}", flush=True)
                return
        finally:
            # Restore the patched globals so they do not leak to other jobs in this
            # process, and so the next window does not wrap the wrapper.
            _sp_spatial.cKDTree = _orig_ckdtree
            if _orig_iterate is not None:
                _dw.iterate_bb_binary_repository = _orig_iterate
            if untagged:
                staging.cleanup()

        try:
            tmp_size = os.path.getsize(output_filename_tmp)
        except OSError:
            tmp_size = 0

        if iterator_error is not None:
            try:
                os.remove(output_filename_tmp)
            except Exception:
                pass
            print(
                f"tracking FAILED: fatal iterator error cam={cam_id} {from_dt} -> {to_dt}: "
                f"{type(iterator_error).__name__}: {iterator_error}; "
                f"tracks before death={tracks_written}; tmp removed: {output_filename_tmp}"
            )
            import sys
            sys.exit(1)

        if success and tmp_size > 0:
            shutil.move(output_filename_tmp, output_filename)
            print(f"tracking done: tracks={tracks_written} had_track_error={had_track_error} -> {output_filename}")
        else:
            try:
                os.remove(output_filename_tmp)
            except Exception:
                pass
            print(
                f"tracking FAILED: success={success} "
                f"had_track_error={had_track_error} tracks={tracks_written} tmp_size={tmp_size}; "
                f"tmp removed: {output_filename_tmp}"
            )
            import sys
            sys.exit(1)

    total = len(job_args_list)
    failures = 0
    for i, kw in enumerate(job_args_list, 1):
        print(f"[tracking_chunk] window {i}/{total}: cam={kw.get('cam_id')} "
              f"{kw.get('from_dt')} -> {kw.get('to_dt')}", flush=True)
        try:
            _track_one(**kw)
        except SystemExit as e:
            # _track_one calls sys.exit(1) on failure; contain it so one bad
            # hour does not abort the remaining windows in this chunk.
            if e.code not in (0, None):
                failures += 1
                print(f"[tracking_chunk] window {i}/{total} FAILED (exit {e.code})", flush=True)
        except Exception as e:
            failures += 1
            import traceback; traceback.print_exc()
            print(f"[tracking_chunk] window {i}/{total} FAILED ({e})", flush=True)
    print(f"[tracking_chunk] done: {total - failures}/{total} ok, {failures} failed", flush=True)
    if failures:
        import sys
        sys.exit(1)
    return True


def job_for_tracking(repo_path, save_path, temp_path, from_dt, to_dt, cam_id,
                     untagged=False, tracklet_join_threshold=None, mm_per_pixel=None,
                     tracklet_speed_limit_mm_s=30.0, max_seconds_gap=4.0):
    """Track a single one-hour window. Thin wrapper around job_for_tracking_chunk so
    existing direct callers (k8s run_tracking, bench harness) keep working unchanged.
    """
    return job_for_tracking_chunk([dict(
        repo_path=repo_path, save_path=save_path, temp_path=temp_path,
        from_dt=from_dt, to_dt=to_dt, cam_id=cam_id,
        untagged=untagged, tracklet_join_threshold=tracklet_join_threshold,
        mm_per_pixel=mm_per_pixel, tracklet_speed_limit_mm_s=tracklet_speed_limit_mm_s,
        max_seconds_gap=max_seconds_gap,
    )])
#################################################################
##### RPI - DETECT
#################################################################
def job_for_process_rpi_videos(video_paths=None, clahe=True, model_type="default", polo_config=None,
                               tag_pixel_diameter=60.0, fps=10, confidence_filter=0.001):
    """Detect tags in RPi (exit + feeder) videos and write one parquet per video.

    tag_pixel_diameter / fps / confidence_filter come from
    settings.rpi_detect_settings (the submitters and runners forward them); the
    defaults here equal the historical hardcoded values so older settings files
    keep producing identical output. They are not encoded in the output
    filename, so changing them does not reprocess videos that already have a
    parquet.
    """
    import bb_behavior.tracking
    import pandas as pd
    from datetime import datetime
    import os
    import gc

    def _build_polo_pipeline(polo_cfg):
        """Build a bb_pipeline Pipeline using PoloLocalizer instead of Localizer.

        Inlined here (not module-level) so slurmhelper can serialize this
        function as a standalone job.
        """
        import pipeline
        import pipeline.pipeline
        import pipeline.objects
        from pipeline.stages import (
            ImageReader,
            LocalizerPreprocessor,
            PoloLocalizer,
            Decoder,
            ResultMerger,
        )

        PoloStages = (
            ImageReader,
            LocalizerPreprocessor,
            PoloLocalizer,
            Decoder,
            ResultMerger,
        )

        conf = pipeline.pipeline.get_auto_config()
        # Merge hyperparameters from polo_cfg; model paths come from
        # config.ini (sed-patched at install time for each machine).
        conf.setdefault("PoloLocalizer", {})
        for key in ("confidence_threshold", "imgsz", "nms_radius", "device"):
            if key in polo_cfg:
                conf["PoloLocalizer"][key] = str(polo_cfg[key])

        return pipeline.Pipeline(
            [pipeline.objects.Image],
            [pipeline.objects.PipelineResult],
            available_stages=PoloStages,
            **conf,
        )

    # Build a POLO pipeline once for the whole shard (avoids per-video model loading)
    decoder_pipeline = None
    if model_type == "polo" and polo_config is not None:
        decoder_pipeline = _build_polo_pipeline(polo_config)
        print("[POLO] pipeline built")

    def detect_rpi_video(videofile, n_frames=None, clahe=True):
        filename = os.path.basename(videofile)
        cam_id = filename.split('_')[0]
        timestamp_str = filename.split('_')[-1].replace('.h264', '')
        timestamp = datetime.strptime(timestamp_str, '%Y-%m-%d-%H-%M-%S')
        frame_info, video_dataframe = bb_behavior.tracking.detect_markers_in_video(
            videofile,
            decoder_pipeline=decoder_pipeline,
            timestamps=None,
            fps=fps,
            cam_id=cam_id,
            clahe=clahe,
            n_frames=n_frames,
            tag_pixel_diameter=tag_pixel_diameter,
            confidence_filter=confidence_filter,
            use_parallel_jobs=False,
            progress=None
        )
        if video_dataframe is None:
            video_dataframe = pd.DataFrame()
        video_dataframe['video_start_timestamp'] = timestamp
        return video_dataframe

    print(f"[rpi] model_type={model_type} clahe={clahe} "
          f"tag_pixel_diameter={tag_pixel_diameter} fps={fps} "
          f"confidence_filter={confidence_filter}", flush=True)

    clahe_suffix = "-c" if clahe else "-nc"
    polo_suffix = "-polo" if model_type == "polo" else ""
    suffix = f"-detections{polo_suffix}{clahe_suffix}"

    for videofile in (video_paths or []):
        # idempotent
        det_path = os.path.splitext(videofile)[0] + f"{suffix}.parquet"
        if os.path.exists(det_path):
            print(f"Skipping already processed video: {videofile}")
            continue

        df = detect_rpi_video(videofile, clahe=clahe)
        dirpath, basename = os.path.split(videofile)
        savename = basename.replace(".h264", f"{suffix}.parquet")
        df.to_parquet(os.path.join(dirpath, savename))

        # Release per-video memory so RSS doesn't accumulate across a bundled chunk.
        # Bundling many videos/task pushed peak RSS toward the 2G cap (a few OOMs);
        # paired with MALLOC_ARENA_MAX=2 in the rpi Slurm exports.
        del df
        gc.collect()

    return True


#################################################################
##### FRAME EXTRACT (cell-seg heavy preprocessing)
#################################################################
def job_for_frame_extract_chunk(work_units):
    """Extract frames for a list of (date, camera) units in one task.

    Each element of ``work_units`` is a self-contained dict produced by
    generate_jobs_frame_extract (date, cam, video_root, frames_root, plus the
    domain knobs). Units that share a date and knobs run in ONE
    GlobalVideoProcessor call with all their cams, so the engine's per-camera
    threads (``max_workers``) decode those cams in parallel instead of one video
    at a time. Imports are inline so slurmhelper can embed this function
    standalone. Per-date errors are contained so one bad date does not abort the
    rest of the chunk; the task exits nonzero if any date failed.

    After each date, every cam's frames on disk are compared with the expected
    set: the engine logs per-video ffmpeg failures only to frame_extractor.log
    and still returns normally, so this is the visible completeness signal.
    """
    import gc
    import os
    from pathlib import Path

    if not work_units:
        return True

    # (date, roots, knobs) -> [cam, ...], in first-seen order.
    groups = {}
    for u in work_units:
        decoder = u.get("decoder", "hevc_cuvid")
        if isinstance(decoder, str) and decoder.lower() == "none":
            decoder = None
        key = (u["date"], u["video_root"], u["frames_root"], u.get("interval_in_sec", 60),
               u.get("fps", 3), u.get("file_format", "png"), decoder, u.get("max_workers", 2))
        groups.setdefault(key, []).append(u["cam"])

    total = len(groups)
    failures = 0
    for i, (key, cams) in enumerate(groups.items(), 1):
        date, video_root, frames_root, interval, fps, file_format, decoder, max_workers = key
        out_dir = Path(frames_root) / date  # engine appends the cam-N subdir
        print(f"[frame_extract_chunk] date {i}/{total}: {date} cams={cams} "
              f"max_workers={max_workers}", flush=True)
        try:
            from frame_extractor.global_video_processor import GlobalVideoProcessor

            out_dir.mkdir(parents=True, exist_ok=True)
            proc = GlobalVideoProcessor(
                base_dir=Path(video_root),
                out_dir=out_dir,
                file_format=file_format,
                interval_in_sec=interval,
                max_workers=max_workers,
                fps=fps,
                dates=[date],
                cams=cams,
                decoder=decoder,
            )
            proc.run()
        except Exception as e:
            failures += 1
            import traceback
            traceback.print_exc()
            print(f"[frame_extract_chunk] date {i}/{total} FAILED ({e})", flush=True)
        finally:
            gc.collect()

        try:
            from frame_extractor.naming import expected_frame_filenames

            for cam in cams:
                mp4s = sorted((Path(video_root) / date / cam).glob("*.mp4"))
                txts = [t for t in (v.with_suffix(".txt") for v in mp4s) if t.exists()]
                expected = expected_frame_filenames(txts, interval, fps, file_format)
                cam_out = out_dir / cam
                present = expected & set(os.listdir(cam_out)) if cam_out.is_dir() else set()
                print(f"[frame_extract_chunk] {date}/{cam}: {len(present)}/{len(expected)} frames present"
                      + ("" if len(present) == len(expected) else f" (see {out_dir}/frame_extractor.log)"),
                      flush=True)
        except Exception as e:
            print(f"[frame_extract_chunk] {date}: coverage check skipped ({e!r})", flush=True)

    print(f"[frame_extract_chunk] done: {total - failures}/{total} dates ok, {failures} failed", flush=True)
    if failures:
        import sys
        sys.exit(1)
    return True


#################################################################
##### BACKGROUND (cell-seg heavy preprocessing)
#################################################################
def job_for_background_chunk(work_units):
    """Generate background images for a list of (date, camera) units in one task.

    Each element of ``work_units`` is a self-contained dict produced by
    generate_jobs_background. Imports are inline (slurmhelper-safe). The
    segmentation model loads once per BackgroundImageGenerator construction, so
    bundling a few cameras per task amortizes that cost. Per-unit errors are
    contained; the task exits nonzero if any unit failed.
    """
    import gc
    from pathlib import Path

    if not work_units:
        return True

    total = len(work_units)
    failures = 0
    for i, u in enumerate(work_units, 1):
        date = u["date"]
        cam = u["cam"]
        print(f"[background_chunk] unit {i}/{total}: {date}/{cam}", flush=True)
        try:
            from background_generator.background_img_generator import BackgroundImageGenerator
            from background_generator.utils import BgImageGenConfig

            # Explicit-dir mode (e.g. bb_monitor single_video_frames) carries the
            # already-resolved cluster paths; date mode reconstructs them.
            if u.get("source_path"):
                source_path = Path(u["source_path"])           # contains cam-N frame dirs
                output_path = Path(u["output_path"])           # generator adds cam/<config-tag>
            else:
                source_path = Path(u["frames_root"]) / date    # contains cam-N frame dirs
                output_path = Path(u["backgrounds_root"]) / date  # generator adds cam/<config-tag>
            output_path.mkdir(parents=True, exist_ok=True)

            cfg_kwargs = dict(
                window_size=u.get("window_size", 10),
                num_median_images=u.get("num_median_images", 200),
                max_cycles=u.get("max_cycles", None),
                jump_size_from_last=u.get("jump_size", 1),
                apply_clahe=u.get("apply_clahe", "post"),
                mask_dilation=u.get("mask_dilation", 15),
                median_computation=u.get("median_computation", "cupy"),
                device=u.get("device", "cuda"),
                frame_interval_sec=u.get("frame_interval_sec", None),
                background_window=u.get("background_window", None),
                memmap_dir=u.get("memmap_dir", None),
                min_frames=u.get("min_frames", 3),
                window_tz=u.get("window_tz", None),
            )
            # Drop None-valued optional knobs so the engine's own defaults apply.
            # (BgImageGenConfig.max_cycles is typed `int` with default None, so
            # passing None explicitly trips pydantic validation; for every optional
            # knob here None == the engine default, so dropping None is equivalent.)
            cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if v is not None}
            # An engine build without window_tz would silently ignore it (pydantic
            # drops unknown fields) and write UTC-anchored windows; fail instead.
            known = getattr(BgImageGenConfig, "model_fields", None) or getattr(BgImageGenConfig, "__fields__", {})
            if "window_tz" in cfg_kwargs and "window_tz" not in known:
                raise RuntimeError(
                    "window_tz is set but this background_generator build does not support it; "
                    "rebuild the comb-background image from the cell-seg main branch")
            config = BgImageGenConfig(**cfg_kwargs)

            gen_kwargs = dict(
                source_path=source_path,
                output_path=output_path,
                config=config,
                cams=[cam],
            )
            # Pass the day filter only when sharding by day, so non-dates runs keep
            # working against an engine build that predates the `dates` parameter.
            if u.get("dates"):
                gen_kwargs["dates"] = u["dates"]

            generator = BackgroundImageGenerator(**gen_kwargs)
            generator.run()
        except Exception as e:
            failures += 1
            import traceback
            traceback.print_exc()
            print(f"[background_chunk] unit {i}/{total} FAILED ({e})", flush=True)
        finally:
            gc.collect()

    print(f"[background_chunk] done: {total - failures}/{total} ok, {failures} failed", flush=True)
    if failures:
        import sys
        sys.exit(1)
    return True


