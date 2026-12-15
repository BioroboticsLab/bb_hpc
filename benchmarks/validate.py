"""Compare benchmark outputs with reference outputs (for example the archived production run).

One row per output in BENCH/validation.csv (rewritten on every call):

  detect       frames and tag detections (detectionsDP) in the new .bbb vs the reference .bbb
  save_detect  the whole table, every column in row order (exact), and its row count
  track        number of tracks and of track detections; track identities are not compared
  rpi          number of detection rows

``exact`` is 1 when every compared quantity is equal. ``max_rel_diff`` is the largest
relative difference of the counts. Equal or near-equal counts show that a run produced
outputs of the expected size; they do not show that the outputs are correct. Only the
save_detect comparison checks values.

Reference paths come from the manifest column reference_output, relative to --reference-root.
For save_detect and track the column may hold "<dill> ; <parquet>".
"""
from pathlib import Path

from .common import fnum, read_csv, read_manifest, write_csv


def bbb_counts(p):
    from bb_binary import load_frame_container
    fc = load_frame_container(str(p))
    return dict(frames=len(fc.frames), tag_detections=sum(len(f.detectionsDP) for f in fc.frames))


def dill_counts(p):
    import dill
    tracks, dets = set(), 0
    with open(p, "rb") as fh:
        while True:
            try:
                batch = dill.load(fh)
            except EOFError:
                break
            for d in batch:  # (timestamp, frame_id, track_id, ...)
                dets += 1
                tracks.add(d[2])
    return dict(tracks=len(tracks), track_detections=dets)


def parquet_rows(p):
    import pyarrow.parquet as pq
    return dict(rows=pq.ParquetFile(p).metadata.num_rows)


def tables_equal(reference, output, batch_size=250_000):
    """True if both Parquet files have the same columns and values in the same row order."""
    import pyarrow.parquet as pq
    old, new = pq.ParquetFile(reference), pq.ParquetFile(output)
    if old.schema_arrow.names != new.schema_arrow.names or old.metadata.num_rows != new.metadata.num_rows:
        return False
    opts = dict(batch_size=batch_size, use_threads=False)
    seen = 0
    for a, b in zip(old.iter_batches(**opts), new.iter_batches(**opts)):
        if not a.to_pandas().equals(b.to_pandas()):
            return False
        seen += len(a)
    return seen == old.metadata.num_rows


def reference_for(stage, unit, root):
    parts = [s.strip() for s in (unit.get("reference_output") or "").split(";") if s.strip()]
    if not parts:
        return None
    if stage == "track":
        hit = [p for p in parts if p.endswith(".dill")]
    elif stage == "save_detect":
        hit = [p for p in parts if p.endswith(".parquet")]
    else:
        hit = parts
    return Path(root) / hit[0] if hit else None


def compare_counts(new, ref):
    diffs = [abs(new[k] - ref[k]) / ref[k] for k in new if ref.get(k)]
    return dict(exact=int(all(new[k] == ref.get(k) for k in new)),
                max_rel_diff=round(max(diffs), 6) if diffs else "")


def validate(bench, reference_root, counters=None):
    """counters: optional {stage: function(path) -> dict of counts}, for tests."""
    bench = Path(bench)
    units = read_manifest(bench / "manifest.csv")
    count = {"detect": bbb_counts, "save_detect": parquet_rows, "track": dill_counts, "rpi": parquet_rows}
    count.update(counters or {})
    out = []
    for r in read_csv(bench / "timings.csv"):
        if r["kind"] not in ("unit", "warmup"):
            continue
        row = dict(run_id=r["run_id"], stage=r["stage"], device=r["device"], unit_id=r["unit_id"], rep=r["rep"],
                   kind=r["kind"], purpose=r["purpose"], output=r.get("output_path", ""))
        ref = reference_for(r["stage"], units.get(r["unit_id"], {}), reference_root)
        if r.get("success") != "1" or not r.get("output_path"):
            out.append(dict(row, check="no output (failed unit)", exact=0))
            continue
        if ref is None or not ref.exists():
            out.append(dict(row, check="no reference", reference=str(ref or ""), exact=""))
            continue
        partial = r["stage"] in ("save_detect", "track") and fnum(r.get("input_seconds")) < 3600
        if partial:
            out.append(dict(row, check="partial window, not compared", exact=""))
            continue
        new_p = bench / r["output_path"]
        new, old = count[r["stage"]](new_p), count[r["stage"]](ref)
        row.update({f"new_{k}": v for k, v in new.items()}, **{f"reference_{k}": v for k, v in old.items()})
        row.update(compare_counts(new, old), check="counts")
        if r["stage"] == "save_detect":
            row.update(check="table (all columns, row order)", exact=int(tables_equal(ref, new_p)))
        out.append(row)
    write_csv(bench / "validation.csv", out)
    n_exact = sum(1 for x in out if x.get("exact") == 1)
    print(f"{len(out)} outputs checked, {n_exact} exact; see {bench / 'validation.csv'}")
    return out
