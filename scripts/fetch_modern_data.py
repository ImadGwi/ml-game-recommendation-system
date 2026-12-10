"""Download the modern Steam catalog (Steam Dataset 2025, Zenodo).

Downloads only the 320 MB CSV package (not the 6.9 GB SQL dump or the
4.9 GB embeddings package), extracts it under ``data/modern2025/`` and
prints the resulting layout. Safe to re-run: skips files already present.

Source: Fountain, D. (2025). The Steam Dataset 2025. Zenodo.
DOI 10.5281/zenodo.17266923 (CC BY 4.0). Collected Aug-Sep 2025 from the
official Steam Web API. See docs/DATA.md for what is/isn't used and why.
"""

import sys
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://zenodo.org/records/17266923/files/"
       "steam_dataset_2025_csv_package_v1.zip?download=1")
DEST = Path("data/modern2025")
ZIP_PATH = DEST / "steam_dataset_2025_csv_package_v1.zip"


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.exists():
        print(f"downloading {URL} -> {ZIP_PATH} (320 MB) ...")
        urllib.request.urlretrieve(URL, ZIP_PATH)
    print("extracting ...")
    with zipfile.ZipFile(ZIP_PATH) as zf:
        zf.extractall(DEST)
    for p in sorted(DEST.rglob("*.csv")):
        print(f"  {p}  ({p.stat().st_size / 1e6:.1f} MB)")
    print("done. The recommender picks this up automatically from data/modern2025/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
