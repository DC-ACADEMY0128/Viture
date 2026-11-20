#!/usr/bin/env python3
"""
Upload recorded takes (JPEG frames + force labels) to Supabase.

Setup once: run supabase/schema.sql in the Supabase SQL editor, then put
SUPABASE_URL and SUPABASE_SERVICE_KEY in .env (gitignored).

  set -a; source .env; set +a
  python scripts/upload_takes.py                    # uploads new takes
  python scripts/upload_takes.py --dry-run          # show what would upload

Each uploaded take gets a `.uploaded` marker so reruns skip it.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import ssl
import urllib.parse
import urllib.request
from pathlib import Path

import certifi

GRAMS_PER_NEWTON = 101.97


def make_call(dry_run: bool):
    if dry_run:
        return lambda method, path, body, ctype="application/json", extra=None: print(method, path)
    url = os.environ["SUPABASE_URL"].rstrip("/")
    key = os.environ["SUPABASE_SERVICE_KEY"]
    # python.org macOS builds ship without root certs; certifi comes with the venv deps
    ctx = ssl.create_default_context(cafile=certifi.where())

    def call(method, path, body, ctype="application/json", extra=None):
        headers = {"Authorization": f"Bearer {key}", "apikey": key, "Content-Type": ctype, **(extra or {})}
        req = urllib.request.Request(url + path, data=body, method=method, headers=headers)
        with urllib.request.urlopen(req, context=ctx) as r:
            return r.read()

    return call


def upload_take(take_dir: Path, raw_root: Path, call) -> int:
    meta = json.loads((take_dir / "timestamps.json").read_text())
    take_id = take_dir.relative_to(raw_root).as_posix()
    to_grams = GRAMS_PER_NEWTON / float(meta["pad"]["counts_per_newton"])
    force_t = {f["idx"]: f["t_ns"] for f in meta["force_timestamps"]}

    take_row = {
        "id": take_id,
        "session": meta["session"],
        "participant": meta["participant"],
        "action": meta["action"],
        "backend": meta["backend"],
        "num_frames": meta["num_frames"],
        "meta": {k: v for k, v in meta.items() if k not in ("camera_timestamps", "force_timestamps")},
    }
    upsert = {"Prefer": "resolution=merge-duplicates"}
    call("POST", "/rest/v1/takes", json.dumps(take_row).encode(), extra=upsert)

    rows = []
    for c in meta["camera_timestamps"]:
        cam, n = c["cam"], c["idx"]
        rel = f"camera_{cam}/{n:05d}.jpg"
        path = f"{take_id}/{rel}"
        call("POST", "/storage/v1/object/frames/" + urllib.parse.quote(path),
             (take_dir / rel).read_bytes(), "image/jpeg", {"x-upsert": "true"})
        with open(take_dir / "force" / f"{n:05d}.pkl", "rb") as f:
            counts = pickle.load(f)
        rows.append({
            "take_id": take_id, "cam": cam, "idx": n, "image_path": path,
            "t_cam_ns": c["t_ns"], "t_force_ns": force_t.get(n),
            "force_g": round(float(counts.sum()) * to_grams, 2),
        })
    call("POST", "/rest/v1/frames", json.dumps(rows).encode(), extra=upsert)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", default="data/trackpad_force/raw")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    raw_root = Path(args.raw_root)
    call = make_call(args.dry_run)
    takes = sorted(p.parent for p in raw_root.rglob("timestamps.json"))
    for take_dir in takes:
        marker = take_dir / ".uploaded"
        if marker.exists():
            continue
        n = upload_take(take_dir, raw_root, call)
        if not args.dry_run:
            marker.touch()
        print(f"{take_dir.relative_to(raw_root)}: {n} frames")
    print(f"done ({len(takes)} takes found)")


if __name__ == "__main__":
    main()
