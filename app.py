import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
from huggingface_hub import hf_hub_download

@st.cache_resource
def get_weights():
    return hf_hub_download(repo_id="YOUR_USERNAME/mci-resnet50", filename="best_v2_model.pth")
import streamlit as st
import torch
import timm
import numpy as np
from PIL import Image
from torchvision import transforms
from io import BytesIO

st.set_page_config(
    page_title="MCI Detector",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Main background — light blue */
    .stApp { background-color: #dbeeff; }
    [data-testid="stAppViewContainer"] { background-color: #dbeeff; }
    [data-testid="stMain"] { background-color: #dbeeff; }

    /* Sidebar — white */
    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 2px solid #b3d9ff;
    }
    [data-testid="stSidebar"] * { color: #000000 !important; }

    /* All headings and text — black */
    h1, h2, h3, h4, h5, h6, p, label, span, div {
        color: #000000 !important;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        border-radius: 10px;
        padding: 15px;
        border: 1.5px solid #93c5fd;
    }
    [data-testid="stMetricLabel"] > div { color: #000000 !important; }
    [data-testid="stMetricValue"] > div { color: #1d4ed8 !important; }

    /* Upload box */
    [data-testid="stFileUploader"] {
        background-color: #ffffff;
        border-radius: 12px;
        border: 2px dashed #3b82f6;
        padding: 10px;
    }

    /* Success / info boxes */
    [data-testid="stAlert"] { border-radius: 10px; }

    /* Progress bars */
    .stProgress > div > div {
    background-color: transparent !important; }

    /* Tables */
    table {
        background-color: #ffffff !important;
        border-radius: 10px;
    }
    th {
        background-color: #1d4ed8 !important;
        color: #ffffff !important;
    }
    td { color: #000000 !important; }

    /* Divider */
    hr { border-color: #93c5fd; }

    /* Buttons */
    .stButton > button {
        background-color: #1d4ed8;
        color: #ffffff !important;
        border-radius: 8px;
        border: none;
    }

    /* Remove padding top */
    .block-container { padding-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────
MEAN      = [0.485, 0.456, 0.406]
STD       = [0.229, 0.224, 0.225]
THRESHOLD = 0.38
N_TTA     = 5
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")
@st.cache_resource
def load_model():
    path = hf_hub_download(repo_id="YOUR-HF-USERNAME/mci-resnet50",
                           filename="best_v2_model.pth")
    model = timm.create_model("resnet50", pretrained=False, num_classes=2)
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(DEVICE).eval()

try:
    model = load_model()
    st.success(f"✅ Model loaded | Device: {DEVICE} | BalAcc: 83.35% | AUC: 91.30%")
except Exception as e:
    st.error(f"❌ Could not load model: {e}")
    st.stop()

    st.markdown("---")
    st.markdown("## 📊 Model Performance")
    st.markdown("""
| Metric | Score |
|---|---|
| Balanced Accuracy | **83.35%** |
| AUC-ROC | **91.30%** |
| CN Recall | **73.08%** |
| MCI Recall | **93.63%** |
    """)

    st.markdown("---")
    st.markdown("## 🔬 About")
    st.markdown("""
**Architecture:** ResNet50

**Pretraining:** ImageNet

**Dataset:** ADNI

**Task:** CN vs MCI

**Slices:** Axial 15–45

**Threshold:** 0.38

**TTA Passes:** 5
    """)

# ── Load model ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    path = hf_hub_download(repo_id="YOUR-HF-USERNAME/mci-resnet50",
                           filename="best_v2_model.pth")
    model = timm.create_model("resnet50", pretrained=False, num_classes=2)
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(DEVICE).eval()

try:
    model = load_model()
    st.success(f"✅ Model loaded | Device: {DEVICE} | BalAcc: 83.35% | AUC: 91.30%")
except Exception as e:
    st.error(f"❌ Could not load model: {e}")
    st.stop()

# ── Title ─────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding:20px 0 10px 0;'>
    <span style='font-size:48px;'>🧠</span>
    <h1 style='color:#1d4ed8 !important; font-size:36px; margin:0;'>
        Early MCI Detection from Brain MRI
    </h1>
    <p style='color:#000000 !important; font-size:16px; margin-top:8px;'>
        Upload a brain MRI slice to classify as
        <b>Cognitively Normal (CN)</b> or
        <b>Mild Cognitive Impairment (MCI)</b>
    </p>
</div>
<hr>
""", unsafe_allow_html=True)

# ── Upload ────────────────────────────────────────────────────
st.markdown("### 📂 Upload Brain MRI Slice")
uploaded = st.file_uploader(
    "Choose a JPG or PNG brain MRI image",
    type=["jpg","jpeg","png"])

if uploaded is not None:
    img_pil = Image.open(uploaded).convert("RGB").resize((224,224))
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

    img_tensor = preprocess(img_pil).unsqueeze(0).to(DEVICE)

    with st.spinner("Analysing MRI slice..."):
        probs = []
        for _ in range(N_TTA):
            aug = tta_tf(img_pil).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                p = torch.softmax(model(aug), dim=1)[0,1].item()
            probs.append(p)
        with torch.no_grad():
            clean = torch.softmax(model(img_tensor), dim=1)[0,1].item()
        probs.append(clean)

        mci_prob   = float(np.mean(probs))
        cn_prob    = 1.0 - mci_prob
        prediction = "MCI" if mci_prob >= THRESHOLD else "CN"
        confidence = mci_prob*100 if prediction=="MCI" else cn_prob*100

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
        except Exception:
            has_cam = False

    st.markdown("---")
    st.markdown("### 🔍 Results")

    col1, col2, col3 = st.columns([1,1,1])

    with col1:
        st.markdown(
            "<p style='text-align:center; font-weight:bold;"
            "color:#000000 !important;'>Input MRI Slice</p>",
            unsafe_allow_html=True)
        st.image(img_pil, use_column_width=True)

    with col2:
        if has_cam:
            st.markdown(
                "<p style='text-align:center; font-weight:bold;"
                "color:#000000 !important;'>Grad-CAM Attention Map</p>",
                unsafe_allow_html=True)
            st.image(overlay, use_column_width=True,
                     caption="Red = region model focused on  |  Masked to brain boundary")
        else:
            st.markdown(
                "<p style='text-align:center; font-weight:bold;"
                "color:#000000 !important;'>MRI Slice</p>",
                unsafe_allow_html=True)
            st.image(img_pil, use_column_width=True)
            st.info("Run: pip install grad-cam")

    with col3:
        if prediction == "MCI":
            box_color  = "#fee2e2"
            text_color = "#b91c1c"
            border_col = "#f87171"
            label_full = "Mild Cognitive Impairment"
        else:
            box_color  = "#dcfce7"
            text_color = "#15803d"
            border_col = "#4ade80"
            label_full = "Cognitively Normal"

        st.markdown(f"""
        <div style='background:{box_color}; border-radius:15px;
                    padding:25px; text-align:center;
                    border:2px solid {border_col};'>
            <p style='color:#000000 !important;
                      font-size:13px; margin:0;'>PREDICTION</p>
            <h1 style='color:{text_color} !important;
                       font-size:56px; margin:5px 0;'>{prediction}</h1>
            <p style='color:#000000 !important;
                      font-size:15px; margin:0;'>{label_full}</p>
            <h3 style='color:#000000 !important;
                       margin:10px 0 0 0;'>Confidence: {confidence:.1f}%</h3>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
            <p style='color:#000000;'><b>CN Probability:</b>  {cn_prob*100:.1f}%</p>
            <p style='color:#000000;'><b>MCI Probability:</b> {mci_prob*100:.1f}%</p>
            """, unsafe_allow_html=True)
        st.progress(float(cn_prob),
                    text=f"CN  — {cn_prob*100:.1f}%")
        st.progress(float(mci_prob),
                    text=f"MCI — {mci_prob*100:.1f}%")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            "<p style='font-weight:bold; color:#000000 !important;'>"
            "Individual TTA Predictions</p>",
            unsafe_allow_html=True)
        for i, p in enumerate(probs):
            lbl   = "MCI" if p >= THRESHOLD else "CN"
            icon  = "🔴" if lbl == "MCI" else "🟢"
            st.markdown(
                f"<p style='color:#000000 !important; margin:2px 0;'>"
                f"&nbsp;&nbsp;Pass {i+1}: {icon} <b>{lbl}</b>"
                f"&nbsp;({p*100:.1f}% MCI)</p>",
                unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📈 Summary")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Prediction",  prediction)
    c2.metric("Confidence",  f"{confidence:.1f}%")
    c3.metric("CN Prob",     f"{cn_prob*100:.1f}%")
    c4.metric("MCI Prob",    f"{mci_prob*100:.1f}%")

else:
    st.markdown("""
    <div style='text-align:center; padding:60px;
                background:#ffffff; border-radius:15px;
                border:2px dashed #3b82f6; margin-top:20px;'>
        <h2 style='color:#1d4ed8 !important;'>📤 Upload an MRI slice above</h2>
        <p style='color:#000000 !important;'>
            Supported: JPG, JPEG, PNG<br>
            Best results with axial brain MRI slices
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("""
<p style='text-align:center; color:#000000 !important; font-size:12px;'>
Early MCI Detection &nbsp;|&nbsp; ResNet50 Transfer Learning &nbsp;|&nbsp;
ADNI Dataset &nbsp;|&nbsp; MTech Project
</p>
""", unsafe_allow_html=True)
