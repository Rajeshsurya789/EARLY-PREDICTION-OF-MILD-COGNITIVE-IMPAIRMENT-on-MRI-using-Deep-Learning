"""
Step 4 - Evaluation (TTA x5 + threshold search) and Grad-CAM visualisation.

Rebuilds the same stratified 80/20 split used in training (seed 42), evaluates the
saved checkpoint, writes confusion matrix + ROC (results.png), val_predictions.csv
and Grad-CAM examples (gradcam.png).

Usage:
    pip install timm grad-cam scikit-learn seaborn matplotlib pandas
    python src/evaluate_gradcam.py --slices data/ADNI_2D_SLICES --ckpt models/best_v2_model.pth --out results
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import timm
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

SEED, BATCH, IMG_SIZE = 42, 32, 224
SLICE_MIN, SLICE_MAX = 15, 45
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
N_TTA = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

val_tf = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                             transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
tta_tf = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                             transforms.RandomHorizontalFlip(),
                             transforms.RandomRotation(8),
                             transforms.ColorJitter(brightness=0.1, contrast=0.1),
                             transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class MRIDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df, self.transform = df.reset_index(drop=True), transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row["path"]).convert("RGB")
        return (self.transform(img) if self.transform else img), int(row["label"])


def build_val_df(slices_dir: Path) -> pd.DataFrame:
    rows = []
    for cls, lbl in [("CN", 0), ("MCI", 1)]:
        for jpg in (slices_dir / cls).glob("*.jpg"):
            parts = jpg.stem.split("__")
            try:
                sn = int(parts[-1])
            except ValueError:
                continue
            if SLICE_MIN <= sn <= SLICE_MAX:
                rows.append({"path": str(jpg), "label": lbl, "subject_id": parts[0], "slice_num": sn})
    df = pd.DataFrame(rows)
    _, val_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    return val_df.reset_index(drop=True)


def load_model(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model = timm.create_model("resnet50", pretrained=False, num_classes=2, drop_rate=0.5)
    model.load_state_dict(state)
    return model.to(DEVICE).eval()


def evaluate(model, val_df, out: Path):
    acc = np.zeros(len(val_df))
    for p in range(N_TTA):
        loader = DataLoader(MRIDataset(val_df, tta_tf), batch_size=BATCH, shuffle=False, num_workers=2)
        probs = []
        with torch.no_grad():
            for imgs, _ in loader:
                probs.extend(torch.softmax(model(imgs.to(DEVICE)), 1)[:, 1].cpu().numpy())
        acc += np.array(probs)
        print(f"TTA pass {p + 1}/{N_TTA} done")
    avg, y = acc / N_TTA, val_df["label"].values

    best_thr, best_bal = 0.5, 0.0
    for t in np.linspace(0.10, 0.90, 81):
        b = balanced_accuracy_score(y, (avg >= t).astype(int))
        if b > best_bal:
            best_bal, best_thr = b, float(t)

    pred = (avg >= best_thr).astype(int)
    auc, cm = roc_auc_score(y, avg), confusion_matrix(y, pred)
    print(f"\nThreshold {best_thr:.2f} | Balanced Acc {best_bal*100:.2f}% | AUC {auc*100:.2f}%")
    print(classification_report(y, pred, target_names=["CN", "MCI"]))
    print("Confusion matrix:\n", cm)

    val_df = val_df.assign(prob=avg, pred=pred, correct=(pred == y).astype(int))
    val_df.to_csv(out / "val_predictions.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax[0], xticklabels=["CN", "MCI"],
                yticklabels=["CN", "MCI"], annot_kws={"size": 14})
    ax[0].set(title=f"Confusion Matrix  BalAcc={best_bal*100:.2f}%", ylabel="True", xlabel="Predicted")
    fpr, tpr, _ = roc_curve(y, avg)
    ax[1].plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {auc*100:.2f}%")
    ax[1].plot([0, 1], [0, 1], "navy", lw=1, ls="--")
    ax[1].fill_between(fpr, tpr, alpha=0.1, color="darkorange")
    ax[1].set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve - CN vs MCI")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(out / "results.png", dpi=150)
    plt.close()
    return val_df, best_thr


def generate_gradcam(model, image_path, threshold):
    img_pil = Image.open(image_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    img_np = np.array(img_pil) / 255.0
    x = val_tf(img_pil).unsqueeze(0).to(DEVICE)
    cam = GradCAM(model=model, target_layers=[model.layer4[-1]])
    heat = cam(input_tensor=x)[0]
    overlay = show_cam_on_image(img_np.astype(np.float32), heat, use_rgb=True)
    with torch.no_grad():
        prob = torch.softmax(model(x), 1)[0, 1].item()
    return img_pil, overlay, prob, ("MCI" if prob >= threshold else "CN")


def gradcam_figure(model, val_df, threshold, out: Path):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    col = 0
    for lbl, name in [(0, "CN"), (1, "MCI")]:
        for _, row in val_df[val_df["label"] == lbl].head(2).iterrows():
            img, overlay, prob, pred = generate_gradcam(model, row["path"], threshold)
            axes[0, col].imshow(img, cmap="gray"); axes[0, col].set_title(f"{name} - Original")
            axes[1, col].imshow(overlay); axes[1, col].set_title(f"Grad-CAM  Pred:{pred} ({prob*100:.1f}%)")
            axes[0, col].axis("off"); axes[1, col].axis("off")
            col += 1
    plt.suptitle("Grad-CAM Attention Maps - CN (cols 1-2) | MCI (cols 3-4)", fontsize=13)
    plt.tight_layout()
    plt.savefig(out / "gradcam.png", dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slices", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--out", default=Path("results"), type=Path)
    ap.add_argument("--threshold", type=float, default=None,
                    help="Use fixed threshold for Grad-CAM (default: searched value)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = load_model(args.ckpt)
    val_df = build_val_df(args.slices)
    print(f"Validation slices: {len(val_df)} | device: {DEVICE}")
    val_df, thr = evaluate(model, val_df, args.out)
    gradcam_figure(model, val_df, args.threshold or thr, args.out)
    print(f"\nSaved results.png, val_predictions.csv, gradcam.png in {args.out}")


if __name__ == "__main__":
    main()
