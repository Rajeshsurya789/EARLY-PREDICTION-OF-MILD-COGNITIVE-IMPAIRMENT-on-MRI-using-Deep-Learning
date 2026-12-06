import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import streamlit as st
import timm
import torch
import torch.nn.functional as F
from matplotlib import cm
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import transforms

# ───────────────────────── Page setup ─────────────────────────
st.set_page_config(
    page_title="NeuroScan AI · MCI Detection from Brain MRI",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }

    /* Background */
    .stApp {
        background: linear-gradient(160deg, #eef2ff 0%, #f5f7ff 45%, #ecfdf5 100%);
    }

    /* Hide side panel, menu and footer */
    [data-testid="stSidebar"], [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapsedControl"] { display: none !important; }
    #MainMenu, footer { visibility: hidden; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1050px; }

    /* Hero */
    .hero {
        text-align: center;
        padding: 38px 24px 30px 24px;
        border-radius: 24px;
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #0ea5e9 100%);
        box-shadow: 0 18px 40px rgba(79, 70, 229, 0.25);
        margin-bottom: 26px;
    }
    .hero .badge {
        display: inline-block; padding: 5px 14px; border-radius: 999px;
        background: rgba(255,255,255,0.18); color: #ffffff;
        font-size: 12px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
    }
    .hero h1 { color: #ffffff; font-size: 38px; font-weight: 800; margin: 14px 0 8px 0; line-height: 1.2; }
    .hero p  { color: #e0e7ff; font-size: 16px; margin: 0 auto; max-width: 640px; line-height: 1.6; }

    /* Cards */
    .card {
        background: #ffffff; border-radius: 20px; padding: 22px;
        border: 1px solid #e5e7f6; box-shadow: 0 8px 24px rgba(30, 41, 59, 0.06);
    }
    .card-title {
        font-size: 13px; font-weight: 700; color: #6366f1; text-transform: uppercase;
        letter-spacing: .08em; margin: 0 0 12px 0; text-align: center;
    }

    /* Bordered containers act as cards */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff; border-radius: 20px !important; border: 1px solid #e5e7f6 !important;
        box-shadow: 0 8px 24px rgba(30, 41, 59, 0.06); padding: 8px 6px;
    }

    /* Steps */
    .steps { display: flex; gap: 14px; margin-bottom: 22px; flex-wrap: wrap; }
    .step {
        flex: 1; min-width: 200px; background: #ffffff; border-radius: 16px; padding: 16px 18px;
        border: 1px solid #e5e7f6; box-shadow: 0 4px 14px rgba(30,41,59,0.04);
    }
    .step b { color: #4f46e5; }
    .step span { color: #475569; font-size: 14px; }

    /* Uploader */
    [data-testid="stFileUploader"] section {
        background: #ffffff; border: 2px dashed #a5b4fc; border-radius: 18px; padding: 22px;
    }
    [data-testid="stFileUploader"] section:hover { border-color: #6366f1; background: #f8faff; }

    /* Prediction card */
    .pred {
        border-radius: 20px; padding: 26px 18px; text-align: center; border: 2px solid;
        box-shadow: 0 8px 24px rgba(30, 41, 59, 0.07);
    }
    .pred .tag  { font-size: 12px; font-weight: 700; letter-spacing: .12em; margin: 0; }
    .pred .big  { font-size: 62px; font-weight: 800; margin: 4px 0 0 0; line-height: 1.1; }
    .pred .full { font-size: 15px; font-weight: 600; margin: 2px 0 14px 0; }
    .pred .conf { display: inline-block; padding: 7px 16px; border-radius: 999px;
                  background: rgba(255,255,255,0.75); font-size: 14px; font-weight: 700; }
    .pred-mci { background: linear-gradient(160deg, #fff1f2, #ffe4e6); border-color: #fda4af; color: #be123c; }
    .pred-cn  { background: linear-gradient(160deg, #ecfdf5, #d1fae5); border-color: #6ee7b7; color: #047857; }

    /* Probability bars */
    .bar-wrap { margin-top: 18px; }
    .bar-label { display: flex; justify-content: space-between; font-size: 13px;
                 font-weight: 600; color: #334155; margin-bottom: 5px; }
    .bar-bg { width: 100%; height: 10px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin-bottom: 12px; }
    .bar-fill-cn  { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #34d399, #10b981); }
    .bar-fill-mci { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #fb7185, #e11d48); }

    /* Misc */
    .notice {
        background: #fffbeb; border: 1px solid #fde68a; color: #92400e; border-radius: 14px;
        padding: 12px 16px; font-size: 13.5px; line-height: 1.55; margin-top: 22px;
    }
    .footer { text-align: center; color: #64748b; font-size: 12.5px; margin-top: 34px; line-height: 1.7; }
    .stat-row { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 6px; }
    .stat { flex: 1; min-width: 120px; background: #f8faff; border: 1px solid #e0e7ff;
            border-radius: 14px; padding: 12px; text-align: center; }
    .stat .v { font-size: 22px; font-weight: 800; color: #4f46e5; }
    .stat .l { font-size: 12px; color: #64748b; font-weight: 600; }
    [data-testid="stImage"] img { border-radius: 14px; }
    [data-testid="stExpander"] { background: #ffffff; border-radius: 14px; border: 1px solid #e5e7f6; }
</style>
""",
    unsafe_allow_html=True,
)

# ───────────────────────── Constants ─────────────────────────
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
THRESHOLD = 0.38
N_TTA = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ───────────────────────── Model ─────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    path = hf_hub_download(repo_id="rajesh-789/mci-resnet50", filename="best_v2_model.pth")
    model = timm.create_model("resnet50", pretrained=False, num_classes=2)
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(DEVICE).eval()


try:
    with st.spinner("Getting the model ready…"):
        model = load_model()
except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()



# Backup Grad-CAM (same method, no extra library). Used ONLY if pytorch_grad_cam fails to load.
def backup_gradcam(model, x, class_idx, img_np, brain_mask):
    layer = model.layer4[-1]
    store = {}

    def fwd(module, inputs, output):
        store["a"] = output
        output.register_hook(lambda g: store.__setitem__("g", g))

    handle = layer.register_forward_hook(fwd)
    try:
        with torch.enable_grad():
            model.zero_grad()
            model(x)[0, class_idx].backward()
    finally:
        handle.remove()
    a, g = store["a"].detach(), store["g"].detach()
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * a).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = cam.cpu().numpy() * brain_mask
    heat = cm.jet(cam)[..., :3].astype(np.float32)
    return np.clip(0.5 * img_np.astype(np.float32) + 0.5 * heat, 0, 1)

preprocess = transforms.Compose(
    [transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
)
tta_tf = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(8),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)

# ───────────────────────── Header ─────────────────────────
st.markdown(
    """
<div class="hero">
    <span class="badge">AI · Brain MRI · Explainable</span>
    <h1>Early Detection of Mild Cognitive Impairment</h1>
    <p>Upload a brain MRI slice and get an instant CN vs MCI prediction,
       with a heat map showing which regions influenced the decision.</p>
</div>

<div class="steps">
    <div class="step"><b>1 · Upload</b><br><span>A skull-stripped axial brain MRI slice (JPG or PNG).</span></div>
    <div class="step"><b>2 · Analyse</b><br><span>ResNet50 with five-pass test-time augmentation.</span></div>
    <div class="step"><b>3 · Understand</b><br><span>Prediction, confidence and a Grad-CAM attention map.</span></div>
</div>
""",
    unsafe_allow_html=True,
)

uploaded = st.file_uploader(
    "Drop a brain MRI slice here, or click to browse",
    type=["jpg", "jpeg", "png"],
)

# ───────────────────────── Inference ─────────────────────────
if uploaded is not None:
    img_pil = Image.open(uploaded).convert("RGB").resize((224, 224))
    img_np = np.array(img_pil) / 255.0
    img_tensor = preprocess(img_pil).unsqueeze(0).to(DEVICE)

    with st.spinner("Analysing MRI slice…"):
        probs = []
        for _ in range(N_TTA):
            aug = tta_tf(img_pil).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                probs.append(torch.softmax(model(aug), dim=1)[0, 1].item())
        with torch.no_grad():
            probs.append(torch.softmax(model(img_tensor), dim=1)[0, 1].item())

        mci_prob = float(np.mean(probs))
        cn_prob = 1.0 - mci_prob
        prediction = "MCI" if mci_prob >= THRESHOLD else "CN"
        confidence = (mci_prob if prediction == "MCI" else cn_prob) * 100

        has_cam, cam_error = False, ""
        try:
            from pytorch_grad_cam import GradCAM
            from pytorch_grad_cam.utils.image import show_cam_on_image
            cam    = GradCAM(model=model, target_layers=[model.layer4[-1]])
            gc_map = cam(input_tensor=img_tensor)[0]
            
            # Create brain mask — pixels brighter than threshold are brain
            # img_np is already 0-1 range, mean across RGB channels
            brain_mask = (img_np.mean(axis=2) > 0.05).astype(np.float32)
            
            # Apply mask — zero out heat map outside brain boundary
            gc_map_masked = gc_map * brain_mask
            
            overlay = show_cam_on_image(img_np.astype(np.float32),
                                        gc_map_masked, use_rgb=True)
            has_cam = True
        except Exception as e:
            cam_error = str(e)
            # Library failed on this server: use the backup so a heat map is still shown
            try:
                brain_mask = (img_np.mean(axis=2) > 0.05).astype(np.float32)
                overlay = backup_gradcam(model, img_tensor,
                                         1 if prediction == "MCI" else 0,
                                         img_np, brain_mask)
                has_cam = True
            except Exception as e2:
                cam_error = f"{cam_error} | backup: {e2}"

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2, gap="medium")

    with col1:
        with st.container(border=True):
            st.markdown('<p class="card-title">Input slice</p>', unsafe_allow_html=True)
            st.image(img_pil, use_container_width=True)

    with col2:
        with st.container(border=True):
            st.markdown('<p class="card-title">Grad-CAM attention</p>', unsafe_allow_html=True)
            if has_cam:
                st.image(overlay, use_container_width=True,
                         caption="Red and yellow: regions that influenced the prediction")
            else:
                st.image(img_pil, use_container_width=True)
                st.caption("Heat map unavailable for this image.")
                if cam_error:
                    st.caption(f"Reason: {cam_error}")

    st.markdown("<br>", unsafe_allow_html=True)

    if prediction == "MCI":
        cls, label_full = "pred-mci", "Mild Cognitive Impairment"
    else:
        cls, label_full = "pred-cn", "Cognitively Normal"

    st.markdown(
        f"""
<div class="pred {cls}">
    <p class="tag">PREDICTION</p>
    <p class="big">{prediction}</p>
    <p class="full">{label_full}</p>
    <span class="conf">Confidence {confidence:.1f}%</span>
</div>

<div class="card" style="margin-top:16px;">
    <p class="card-title">Class probabilities</p>
    <div class="bar-wrap">
        <div class="bar-label"><span>Cognitively Normal (CN)</span><span>{cn_prob*100:.1f}%</span></div>
        <div class="bar-bg"><div class="bar-fill-cn" style="width:{cn_prob*100:.1f}%"></div></div>
        <div class="bar-label"><span>Mild Cognitive Impairment (MCI)</span><span>{mci_prob*100:.1f}%</span></div>
        <div class="bar-bg"><div class="bar-fill-mci" style="width:{mci_prob*100:.1f}%"></div></div>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    with st.expander("See the individual test-time augmentation passes"):
        for i, p in enumerate(probs):
            lbl = "MCI" if p >= THRESHOLD else "CN"
            icon = "🔴" if lbl == "MCI" else "🟢"
            name = f"Pass {i + 1}" if i < N_TTA else "Original image"
            st.write(f"{icon} **{name}** → {lbl} ({p * 100:.1f}% MCI)")
else:
    st.markdown(
        """
<div class="card" style="text-align:center; margin-top:14px;">
    <p style="font-size:42px; margin:0;">📤</p>
    <p style="color:#334155; font-weight:700; font-size:17px; margin:6px 0 4px 0;">No image yet</p>
    <p style="color:#64748b; font-size:14px; margin:0;">
        Upload a skull-stripped axial brain MRI slice to see the prediction and attention map.
    </p>
</div>
""",
        unsafe_allow_html=True,
    )

# ───────────────────────── About ─────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
with st.expander("About this model"):
    st.markdown(
        """
<div class="stat-row">
    <div class="stat"><div class="v">83.35%</div><div class="l">Balanced accuracy</div></div>
    <div class="stat"><div class="v">91.30%</div><div class="l">AUC-ROC</div></div>
    <div class="stat"><div class="v">93.63%</div><div class="l">MCI recall</div></div>
    <div class="stat"><div class="v">73.08%</div><div class="l">CN recall</div></div>
</div>
<p style="color:#475569; font-size:14px; line-height:1.7; margin-top:14px;">
<b>Architecture:</b> ResNet50 (ImageNet pretrained) · <b>Data:</b> ADNI T1-weighted MRI,
skull stripped with HD-BET · <b>Input:</b> axial slices 15 to 45 · <b>Inference:</b> 5-pass TTA,
decision threshold 0.38 · <b>Explainability:</b> Grad-CAM on the last convolutional block.
</p>
""",
        unsafe_allow_html=True,
    )

st.markdown(
    """
<div class="notice">
<b>For research and education only.</b> This tool is not a medical device and does not give a diagnosis.
Results are produced by a model trained on a single research dataset and have not been clinically validated.
Please consult a qualified clinician for any health concern.
</div>

<div class="footer">
    Built with ResNet50, HD-BET, Grad-CAM and Streamlit · Data from the ADNI database (adni.loni.usc.edu)
</div>
""",
    unsafe_allow_html=True,
)
