"""Download selected MERL materials (and the official reader code) from Zenodo.

The Zenodo record (CC-BY-SA-4.0, doi:10.5281/zenodo.8101681) is a single 1.3 GB zip.
We use HTTP range requests (remotezip) to pull only the files we need.

    python experiments/00_download_merl.py                      # materials from configs/common.yaml
    python experiments/00_download_merl.py --materials nickel pink-felt
    python experiments/00_download_merl.py --list               # list every material in the archive
"""
import argparse
from pathlib import Path

from remotezip import RemoteZip

from brdf.common.config import load_common

ZENODO_URL = "https://zenodo.org/api/records/8101681/files/BRDFDatabase.zip/content"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--materials", nargs="*", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--no-code", action="store_true", help="skip the official sample code")
    args = ap.parse_args()

    cfg = load_common()
    data_dir = Path(cfg["paths"]["merl_dir"])
    code_dir = Path(cfg["paths"]["data_root"]) / "merl_code"
    data_dir.mkdir(parents=True, exist_ok=True)

    with RemoteZip(ZENODO_URL) as z:
        infos = z.infolist()
        binaries = {Path(i.filename).stem: i for i in infos if i.filename.endswith(".binary")}
        if args.list:
            print(f"{len(binaries)} materials:")
            print("\n".join(sorted(binaries)))
            return

        wanted = args.materials or cfg["candidate_materials"]
        for m in wanted:
            if m not in binaries:
                raise SystemExit(f"material '{m}' not in archive; run with --list")
            dst = data_dir / f"{m}.binary"
            if dst.exists() and dst.stat().st_size == binaries[m].file_size:
                print(f"[skip] {dst}")
                continue
            print(f"[get ] {m} ({binaries[m].file_size / 1e6:.1f} MB)")
            dst.write_bytes(z.read(binaries[m]))

        if not args.no_code:
            code_dir.mkdir(parents=True, exist_ok=True)
            for i in infos:
                parts = Path(i.filename).parts
                if "code" in parts and not i.is_dir():
                    dst = code_dir / Path(i.filename).name
                    if not dst.exists():
                        print(f"[code] {i.filename}")
                        dst.write_bytes(z.read(i))


if __name__ == "__main__":
    main()
