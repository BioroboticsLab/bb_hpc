"""Copy benchmark inputs to local disk before timing, and freeze the manifest.

The source is only read. Everything is written under BENCH/inputs. Existing copies
are kept when they match the source; a copy that differs is an error (use a fresh
BENCH), so earlier inputs are never silently replaced.

Camera-hours: bb_binary stores a detection file under the 20-minute directory in
which its first frame falls (YYYY/MM/DD/HH/MM). A file that starts before and ends
after a 20-minute boundary also appears in the next directory as a relative
symlink. On CIFS mounts that link can appear as a second regular file. The bb_binary
reader follows such links only in the first directory of the requested window (so
that the start of the hour is read) and skips them in later directories (so frames
are not read twice). Staging therefore keeps one regular file per name in its
primary directory and restores every other occurrence as a relative symlink, after
checking that all copies are byte-identical. Conflicting copies and stale regular
aliases in BENCH are rejected; the source is never modified.
"""
import os
import re
import shutil
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .common import UNIT_TYPE, hour_window, read_manifest, write_csv

BBB_NAME = re.compile(r"^Cam_(\d+)_(\d{4}-\d\d-\d\dT[\d_.]+Z?)--(\d{4}-\d\d-\d\dT[\d_.]+Z?)\.bbb$")


def bucket(dt):
    """bb_binary directory (YYYY/MM/DD/HH/MM, 20-minute buckets) for a UTC datetime."""
    return dt.replace(minute=dt.minute // 20 * 20, second=0, microsecond=0).strftime("%Y/%m/%d/%H/%M")


def parse_bbb_time(s):
    s = s.rstrip("Z")
    for fmt in ("%Y-%m-%dT%H_%M_%S.%f", "%Y-%m-%dT%H_%M_%S"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    raise ValueError(f"cannot parse bb_binary time {s!r}")


def stage_boundary_files(source, dest, files, check_only=False):
    """Stage bb_binary files and restore boundary links, even if the source shows them as regular files.

    files: dicts with rel_path (relative to source), from_ts (first frame, UNIX s) and optionally
    bytes. Rows sharing a file name are one detection file listed under several directories.
    Returns (n_primary_files, n_links)."""
    source, dest = Path(source), Path(dest)
    groups = defaultdict(list)
    for row in files:
        rel = Path(row["rel_path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(rel)
        groups[rel.name].append(row)
    links = 0
    for name, rows in groups.items():
        start = datetime.fromtimestamp(float(rows[0]["from_ts"]), timezone.utc)
        primary = Path(bucket(start)) / name
        payload = (source / primary).read_bytes()
        for row in rows:
            rel = Path(row["rel_path"])
            if row.get("bytes") not in (None, "") and len(payload) != int(row["bytes"]):
                raise ValueError(f"Wrong size for {rel}")
            if rel != primary and (source / rel).read_bytes() != payload:
                raise ValueError(f"Conflicting boundary file {rel}")
        target = dest / primary
        if target.is_symlink():
            raise ValueError(f"Expected a regular primary file at {target}")
        if target.exists() or check_only:
            if target.read_bytes() != payload:
                raise ValueError(f"Stale staged input {target}. Use a fresh benchmark directory.")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as out:
                out.write(payload)
        for rel in {Path(row["rel_path"]) for row in rows} - {primary}:
            alias = dest / rel
            if alias.is_symlink() or alias.exists() or check_only:
                if not alias.is_symlink() or alias.resolve() != target.resolve():
                    raise ValueError(f"Expected a link at {alias}. Use a fresh benchmark directory.")
            else:
                alias.parent.mkdir(parents=True, exist_ok=True)
                alias.symlink_to(os.path.relpath(target, alias.parent))
            links += 1
    return len(groups), links


def find_hour_files(repo, cam_id, t0, t1):
    """Every .bbb of one camera in a bb_binary repo that overlaps [t0, t1), in every directory it is listed."""
    repo = Path(repo)
    rows, d = [], t0 - timedelta(minutes=20)
    seen_dirs = set()
    while d <= t1:  # the directory starting at t1 can hold a link to a file that began before t1
        sub = repo / bucket(d)
        d += timedelta(minutes=20)
        if sub in seen_dirs or not sub.is_dir():
            continue
        seen_dirs.add(sub)
        for p in sorted(sub.iterdir()):
            m = BBB_NAME.match(p.name)
            if not m or int(m.group(1)) != int(cam_id):
                continue
            f0, f1 = parse_bbb_time(m.group(2)), parse_bbb_time(m.group(3))
            if f0 < t1 and f1 > t0:
                rows.append(dict(rel_path=str(p.relative_to(repo)), from_ts=f0.timestamp(),
                                 to_ts=f1.timestamp(), bytes=p.stat().st_size))
    return rows


def copy_input(src, dst, check_only=False):
    """Copy src to dst unless an identical-size copy exists; a differing copy is an error."""
    src, dst = Path(src), Path(dst)
    if dst.exists():
        if dst.stat().st_size != src.stat().st_size:
            raise ValueError(f"Stale staged input {dst}. Use a fresh benchmark directory.")
        return dst
    if check_only:
        raise FileNotFoundError(f"not staged: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp)
    tmp.replace(dst)
    return dst


def stage(manifest, source_root, bench, unit_types=None, check_only=False, hour_minutes=60):
    """Stage every manifest unit (optionally only some unit types) into BENCH/inputs.

    Writes BENCH/manifest.csv (staged_path relative to BENCH) and BENCH/hour_files.csv."""
    source_root, bench = Path(source_root), Path(bench)
    units = read_manifest(manifest)
    wanted = set(unit_types or UNIT_TYPE.values())
    missing = []
    for u in units.values():
        if u["unit_type"] not in wanted:
            continue
        src = source_root / u["input_path"]
        need = [src] + ([src.with_suffix(".txt")] if u["unit_type"] == "hive_video" else [])
        missing += [str(p) for p in need if not p.exists()]
    if missing:
        raise SystemExit("missing inputs (nothing staged):\n  " + "\n  ".join(missing))

    inputs = bench / "inputs"
    out_rows, hour_rows = [], []
    for uid, u in units.items():
        t = u["unit_type"]
        if t not in wanted:
            continue
        src = source_root / u["input_path"]
        u = dict(u)
        if t == "hive_video":
            dst = copy_input(src, inputs / "videos" / uid / src.name, check_only)
            side = copy_input(src.with_suffix(".txt"), dst.with_suffix(".txt"), check_only)
            n_lines = sum(1 for _ in open(side))
            if u.get("frames") and int(float(u["frames"])) != n_lines:
                raise SystemExit(f"{uid}: timestamp file has {n_lines} lines, manifest says {u['frames']}")
            u.update(staged_path=str(dst.relative_to(bench)), staged_bytes=dst.stat().st_size, frames=n_lines)
        elif t == "pi_clip":
            dst = copy_input(src, inputs / "clips" / uid / src.name, check_only)
            u.update(staged_path=str(dst.relative_to(bench)), staged_bytes=dst.stat().st_size)
        elif t == "camera_hour":
            repo = inputs / "bbb_repo" / (Path(u["input_path"]).name or "repo")
            t0, t1 = hour_window(u, hour_minutes)
            files = find_hour_files(src, u["cam_id"], t0, t1)
            if not files:
                raise SystemExit(f"{uid}: no .bbb files of camera {u['cam_id']} overlap {t0}--{t1} in {src}")
            n_primary, n_links = stage_boundary_files(src, repo, files, check_only)
            nbytes = sum({Path(f["rel_path"]).name: int(f["bytes"]) for f in files}.values())
            starting = sum(1 for f in files if f["from_ts"] >= t0.timestamp())
            print(f"[hour] {uid}: {n_primary} files ({starting} start inside the window), {n_links} links")
            hour_rows += [dict(unit_id=uid, **f) for f in files]
            u.update(staged_path=str(repo.relative_to(bench)), staged_bytes=nbytes, n_bbb=n_primary)
        else:
            raise SystemExit(f"{uid}: unknown unit_type {t!r}")
        out_rows.append(u)
        print(f"[{t}] {uid} staged")
    if not check_only:
        write_csv(bench / "manifest.csv", out_rows)
        if hour_rows:
            write_csv(bench / "hour_files.csv", hour_rows)
    print(f"{len(out_rows)} units {'checked' if check_only else 'staged'} in {bench}")
    return out_rows
