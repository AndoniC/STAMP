"""Download DAIR-V2X-I (images + annotations/calibration, no LiDAR) from the official public Google Drive folder.

The folder is linked from https://github.com/AIR-THU/DAIR-V2X ("Public-V2X-Datasets"). Popular public files hit
Google's anonymous download quota ("Too many users have viewed or downloaded this file recently"); the quota resets
within ~24 h, so this script retries every ``--wait`` minutes until every file is complete or ``--hours`` elapse.

Usage:
    python tools/datasets/download_dair_v2x_i.py [--out data/dair_v2x_i/raw] [--wait 30] [--hours 36]

Needs ``gdown``. To keep it out of the main environment, install it in a separate folder
(``python -m pip install --target third_party/gdown gdown``) and pass ``--gdown-dir third_party/gdown``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repository root
# (Drive id, file name, size in bytes from the Drive metadata)
FILES = [
    ("1RvAQ1O04z46i1YfZelo-TV38aPEvo22z", "single-infrastructure-side.zip", 71_897_997),
    ("1IjCNnANJLzkONVaxaB_Yxeah714H8zvE", "single-infrastructure-side-image.zip", 1_873_535_988),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wait", type=float, default=30, help="minutes between attempts")
    parser.add_argument("--hours", type=float, default=36, help="give up after this many hours")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "dair_v2x_i" / "raw", help="download folder")
    parser.add_argument("--gdown-dir", type=Path, help="folder where gdown was installed with pip --target")
    args = parser.parse_args()
    if args.gdown_dir:
        sys.path.insert(0, str(args.gdown_dir.resolve()))
    import gdown

    raw = args.out
    raw.mkdir(parents=True, exist_ok=True)

    deadline = time.time() + args.hours * 3600
    while True:
        pending = [f for f in FILES if not (raw / f[1]).exists() or (raw / f[1]).stat().st_size != f[2]]
        if not pending:
            print("all files downloaded", flush=True)
            return
        for file_id, name, size in pending:
            try:
                gdown.download(id=file_id, output=str(raw / name), quiet=True, resume=True)
                got = (raw / name).stat().st_size
                print(f"{time.strftime('%H:%M')} {name}: {got} / {size} bytes", flush=True)
            except Exception as error:  # noqa: BLE001 - quota errors are retried
                print(f"{time.strftime('%H:%M')} {name}: {str(error).strip().splitlines()[0]}", flush=True)
        if time.time() > deadline:
            sys.exit("gave up: quota still exceeded")
        time.sleep(args.wait * 60)


if __name__ == "__main__":
    main()
