"""
Step 1 - Skull stripping of ADNI 3D NIfTI MRI volumes using HD-BET.

Input  : <src>/CN/*.nii(.gz) and <src>/MCI/*.nii(.gz)
Output : <dst>/CN/*.nii.gz  and <dst>/MCI/*.nii.gz  + hdbet_batch_report.csv

Usage:
    pip install hd-bet nibabel pandas tqdm
    python src/skull_strip_hdbet.py --src data/ADNI_3D_Nifti --dst data/ADNI_Clean_Selected_HDBET
    python src/skull_strip_hdbet.py --src ... --dst ... --device cuda
"""
import argparse
import subprocess
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

CLASSES = ["CN", "MCI"]


def nifti_files(folder: Path):
    return sorted(list(folder.glob("*.nii")) + list(folder.glob("*.nii.gz")))


def stem_of(path: Path) -> str:
    name = path.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return path.stem


def main():
    ap = argparse.ArgumentParser(description="HD-BET skull stripping (ADNI)")
    ap.add_argument("--src", required=True, type=Path, help="Folder with CN/ and MCI/ NIfTI volumes")
    ap.add_argument("--dst", required=True, type=Path, help="Output folder for skull-stripped volumes")
    ap.add_argument("--device", default="cpu", help="cpu or cuda (default: cpu)")
    args = ap.parse_args()

    for cls in CLASSES:
        (args.dst / cls).mkdir(parents=True, exist_ok=True)

    rows = [{"class": c, "path": f} for c in CLASSES for f in nifti_files(args.src / c)]
    print(f"Found {len(rows)} volumes in {args.src}")

    results, ok, fail = [], 0, 0
    for row in tqdm(rows, desc="HD-BET"):
        src = row["path"]
        out = args.dst / row["class"] / f"{stem_of(src)}.nii.gz"

        if out.exists():              # allows resuming an interrupted run
            ok += 1
            results.append({"class": row["class"], "src": str(src), "output": str(out), "status": "skipped"})
            continue

        cmd = ["hd-bet", "-i", str(src), "-o", str(out), "-device", args.device, "--disable_tta"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True)
            status = "ok" if r.returncode == 0 else "failed"
            ok += status == "ok"
            fail += status != "ok"
            results.append({"class": row["class"], "src": str(src), "output": str(out),
                            "status": status, "returncode": r.returncode})
        except Exception as e:  # noqa: BLE001
            fail += 1
            results.append({"class": row["class"], "src": str(src), "output": str(out),
                            "status": "exception", "error": str(e)})

    pd.DataFrame(results).to_csv(args.dst / "hdbet_batch_report.csv", index=False)
    print(f"\nCompleted: {ok} | Failed: {fail} | Report: {args.dst / 'hdbet_batch_report.csv'}")


if __name__ == "__main__":
    main()
