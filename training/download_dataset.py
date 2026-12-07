"""Download the public dataset into dataset/raw/ (works on Windows, Linux, macOS; no git needed).

Source : https://github.com/chandrikadeb7/Face-Mask-Detection  (folder `dataset/`, MIT license)
Pinned : commit 7e500749401bad4bb338790fbdb89b58e41ef2d9
Expected: with_mask = 2165 files, without_mask = 1930 files (4095 total)

    python training/download_dataset.py            # -> dataset/raw/
    python training/download_dataset.py --dest D   # custom destination
Download size is roughly 300 MB (the repository archive); only dataset/ is extracted.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

COMMIT = "7e500749401bad4bb338790fbdb89b58e41ef2d9"
URL = f"https://codeload.github.com/chandrikadeb7/Face-Mask-Detection/zip/{COMMIT}"
EXPECTED = {"with_mask": 2165, "without_mask": 1930}
ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, default=ROOT / "dataset" / "raw")
    ap.add_argument("--force", action="store_true", help="overwrite existing class folders")
    args = ap.parse_args()

    if all((args.dest / c).is_dir() for c in EXPECTED) and not args.force:
        print(f"{args.dest} already contains the class folders. Use --force to download again.")
        return 0

    args.dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "repo.zip"
        print(f"Downloading {URL}")
        with urllib.request.urlopen(URL, timeout=60) as resp, open(archive, "wb") as out:
            total, done = int(resp.headers.get("Content-Length", 0)), 0
            while chunk := resp.read(1 << 20):
                out.write(chunk); done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
        print("\nExtracting dataset/ ...")
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                parts = Path(info.filename).parts          # <repo>-<sha>/dataset/<class>/<file>
                if len(parts) == 4 and parts[1] == "dataset" and parts[2] in EXPECTED and not info.is_dir():
                    target = args.dest / parts[2] / parts[3]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)

    ok = True
    for cname, n in EXPECTED.items():
        found = sum(1 for p in (args.dest / cname).iterdir() if p.is_file())
        print(f"  {cname}: {found} files (expected {n}) {'OK' if found == n else 'MISMATCH'}")
        ok &= found == n
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
