import torch
import timm
import numpy as np
from PIL import Image
from torchvision import transforms

# ── CONFIG ────────────────────────────────────────────────────
MODEL_PATH = "best_v2_model.pth"   # put .pth in same folder as this file
THRESHOLD  = 0.38
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN       = [0.485, 0.456, 0.406]
STD        = [0.229, 0.224, 0.225]

# ── LOAD MODEL ────────────────────────────────────────────────
def load_model(path=MODEL_PATH):
    model = timm.create_model("resnet50", pretrained=False, num_classes=2)
    ckpt  = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(DEVICE).eval()
    print(f"Model loaded from: {path}")
    print(f"Device: {DEVICE}")
    return model

# ── PREDICT SINGLE IMAGE ──────────────────────────────────────
def predict(model, image_path, threshold=THRESHOLD, n_tta=5):
    img_pil = Image.open(image_path).convert("RGB").resize((224,224))
    img_np  = np.array(img_pil) / 255.0

    preprocess = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)])
    tta_tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(8),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)])

    probs = []
    # TTA passes
    for _ in range(n_tta):
        aug = tta_tf(img_pil).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            p = torch.softmax(model(aug), dim=1)[0,1].item()
        probs.append(p)
    # Clean pass
    img_t = preprocess(img_pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        p = torch.softmax(model(img_t), dim=1)[0,1].item()
    probs.append(p)

    mci_prob   = float(np.mean(probs))
    cn_prob    = 1.0 - mci_prob
    prediction = "MCI" if mci_prob >= threshold else "CN"
    confidence = mci_prob*100 if prediction=="MCI" else cn_prob*100

    return {
        "prediction": prediction,
        "confidence": confidence,
        "cn_prob":    cn_prob * 100,
        "mci_prob":   mci_prob * 100
    }

# ── TEST ─────────────────────────────────────────────────────
if __name__ == "__main__":
    model = load_model()
    print("Model ready. Use predict(model, 'your_image.jpg') to classify.")

    # Example usage:
    result = predict(model, "D:\MCI_Project\verymildDem32.jpg")
    print(result)
