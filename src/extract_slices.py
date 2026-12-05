"""
Step 2 - Extract 2D slices from skull-stripped volumes.

For every volume: clip intensities to the 1st-99th percentile, scale to [0, 1],
take slices 15..45 along each of the three anatomical planes (axial, coronal,
sagittal), replicate to 3 channels, resize to 224x224 and save as JPEG.

Input  : <hdbet>/CN/*.nii.gz and <hdbet>/MCI/*.nii.gz
Output : <out>/CN/<subject>__<plane>__<idx>.jpg  (same for MCI)

Usage:
    python src/extract_slices.py --hdbet data/ADNI_Clean_Selected_HDBET --out data/ADNI_2D_SLICES
"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image
from tqdm.auto import tqdm

CLASSES = ["CN", "MCI"]
PLANES = [(0, "ax"), (1, "cor"), (2, "sag")]


def normalise(vol: np.ndarray) -> np.ndarray:
    p1, p99 = np.percentile(vol, [1, 99])
    vol = np.clip(vol, p1, p99)
    return (vol - p1) / (p99 - p1 + 1e-6)


def get_slice(vol: np.ndarray, axis: int, idx: int) -> np.ndarray:
    if axis == 0:
        return vol[idx, :, :]
    if axis == 1:
        return vol[:, idx, :]
    return vol[:, :, idx]


def main():
    ap = argparse.ArgumentParser(description="2D slice extraction from HD-BET volumes")
    ap.add_argument("--hdbet", required=True, type=Path, help="Skull-stripped volumes (CN/, MCI/)")
    ap.add_argument("--out", required=True, type=Path, help="Output folder for JPEG slices")
    ap.add_argument("--slice-min", type=int, default=15)
    ap.add_argument("--slice-max", type=int, default=45)
    ap.add_argument("--size", type=int, default=224)
    args = ap.parse_args()

    for cls in CLASSES:
        (args.out / cls).mkdir(parents=True, exist_ok=True)

    for cls in CLASSES:
        subjects = sorted(list((args.hdbet / cls).glob("*.nii")) +
                          list((args.hdbet / cls).glob("*.nii.gz")))
        print(f"{cls}: {len(subjects)} subjects")

        for path in tqdm(subjects, desc=cls):
            vol = normalise(nib.load(str(path)).get_fdata().astype(np.float32))
            subj_id = path.name.replace(".nii.gz", "").replace(".nii", "")

            for axis, plane in PLANES:
                n = vol.shape[axis]
                for idx in range(args.slice_min, min(args.slice_max, n - 1) + 1):
                    slc = get_slice(vol, axis, idx)
                    gray = (slc * 255).astype(np.uint8)
                    rgb = np.stack([gray] * 3, axis=-1)
                    img = Image.fromarray(rgb).resize((args.size, args.size), Image.BILINEAR)
                    img.save(args.out / cls / f"{subj_id}__{plane}__{idx:03d}.jpg", quality=95)

    print("\nSlice extraction complete")
    for cls in CLASSES:
        print(f"  {cls}: {len(list((args.out / cls).glob('*.jpg')))} slices")


if __name__ == "__main__":
    main()
