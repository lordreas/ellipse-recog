"""Download Wild-Places files from the CSIRO Data Access Portal (public collection csiro:56372, CC BY-NC-SA 4.0).

Default: the submap poses and the Clouds_downsampled folder of the 8 sequences (the folder the official
test split script `eval/generate_splits/testing_sets.py` uses), about 19.5 GB in 63,000 files.
The file list comes from the public DAP API; each file has a presigned link. Files whose size on disk
already matches the listing are skipped (resume). Four connections.

Usage: python -I wildplaces_download.py <target_dir> [--folders Clouds_downsampled ...]
"""

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://data.csiro.au/dap/ws/v2/collections/72328/data"
UA = {"User-Agent": "dataset-client/1.0"}


def fetch(url: str, dest: Path, size: int) -> str:
    if dest.exists() and dest.stat().st_size == size:
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    err = None
    for attempt in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                tmp.write_bytes(r.read())
            if tmp.stat().st_size != size:
                raise OSError(f"size {tmp.stat().st_size} != {size}")
            tmp.replace(dest)
            return "ok"
        except Exception as e:  # noqa: BLE001
            code = getattr(e, "code", None)
            if code in (403, 429):
                raise RuntimeError(f"refused {code}: {dest}") from e
            err = e
            time.sleep(15 * (attempt + 1))
    print(f"failed: {dest}: {err!r}", flush=True)
    return "fail"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--folders", nargs="+", default=["Clouds_downsampled"])
    a = ap.parse_args()
    target = Path(a.target)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(API, headers=UA), timeout=300) as r:
                files = json.load(r)["file"]
            break
        except OSError:
            if attempt == 4:
                raise
            time.sleep(30)
    want = []
    for f in files:
        parts = f["filename"].split("/")
        if parts[-1] == "submap_poses.csv" or (len(parts) == 3 and parts[1] in a.folders):
            want.append((f["presignedLink"]["href"], target / f["filename"], int(f["fileSize"])))
    total = sum(w[2] for w in want)
    print(f"{len(want)} files, {total / 1e9:.2f} GB", flush=True)
    target.mkdir(parents=True, exist_ok=True)
    (target / "file_list.json").write_text(json.dumps([[str(p.relative_to(target)), s] for _, p, s in want]))
    counts = {"ok": 0, "skip": 0, "fail": 0}
    with ThreadPoolExecutor(4) as ex:
        for i, res in enumerate(ex.map(lambda w: fetch(*w), want)):
            counts[res] += 1
            if i % 5000 == 0:
                print(i, counts, flush=True)
    print("done", counts, flush=True)
    return 1 if counts["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
