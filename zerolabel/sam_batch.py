"""Run SAM 3.1 on several videos, never paying twice.

A video is skipped when outputs/sam_raw/<name>/circle.jsonl already exists (the cache).
--repeat k stores k extra identical calls in outputs/sam_raw/<name>/repeat<i>/ (variability study).
--dry-run lists the calls that would be made and makes none.

WARNING: every call is billed by Meta.

Usage:
    python -m zerolabel.sam_batch --videos level1_s1 level2_s1 --dry-run
"""
import argparse
import os
import shutil
import time
from pathlib import Path

DATA = Path("data/synth")
RAW = Path("outputs/sam_raw")


def planned(names: list[str], repeat: int) -> list[tuple[str, Path]]:
    calls = []
    for n in names:
        if repeat:
            calls += [(n, RAW / n / f"repeat{i}" / "circle.jsonl") for i in range(1, repeat + 1)
                      if not (RAW / n / f"repeat{i}" / "circle.jsonl").exists()]
        elif not (RAW / n / "circle.jsonl").exists():
            calls.append((n, RAW / n / "circle.jsonl"))
    return calls


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", required=True, help="names of folders in data/synth")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    calls = planned(a.videos, a.repeat)
    for n, out in calls:
        print(f"would call SAM on {Path(a.data) / n / 'video.mp4'} -> {out}")
    print(f"{len(calls)} call(s) planned")
    if a.dry_run or not calls:
        return

    from dotenv import load_dotenv
    from zerolabel.sam_client import segment_once, upload
    load_dotenv()
    key = os.environ.get("MODEL_API_KEY")
    if not key:
        raise SystemExit("MODEL_API_KEY is missing: check the .env file")
    uploaded: dict[str, str] = {}
    for n, out in calls:
        if n not in uploaded:
            uploaded[n] = upload(Path(a.data) / n / "video.mp4", key)
        out.parent.mkdir(parents=True, exist_ok=True)
        best = (-1, None, False)
        for attempt in range(1, a.retries + 1):
            tmp = out.parent / f"_attempt{attempt}.jsonl"
            got, complete = segment_once(uploaded[n], "circle", key, tmp, "lossless")
            if got > best[0] or (complete and got == best[0]):
                best = (got, tmp, complete)
            if complete:
                break
            time.sleep(5)
        dst = out if best[2] else out.with_name("circle.incomplete.jsonl")
        shutil.copyfile(best[1], dst)
        for t in out.parent.glob("_attempt*.jsonl"):
            t.unlink()
        print(f"{n}: {best[0]} frames with detections -> {dst} "
              f"({'complete' if best[2] else 'INCOMPLETE, not used as cache'})")
    print(f"done: {len(calls)} call(s)")


if __name__ == "__main__":
    main()
