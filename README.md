# Early Detection of Mild Cognitive Impairment (MCI) from Brain MRI using ResNet50 and Grad-CAM

An explainable deep learning system that classifies brain MRI slices as **Cognitively Normal (CN)** or **Mild Cognitive Impairment (MCI)** and highlights the regions that influenced the decision.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://YOUR-APP-NAME.streamlit.app)

> **Live demo:** https://YOUR-APP-NAME.streamlit.app  
> Upload a skull-stripped brain MRI slice (try the images in `sample_images/`) and get the prediction with a Grad-CAM heat map.

> **Disclaimer:** Research prototype for education only. It is not a medical device and must not be used for clinical diagnosis.

---

## Highlights

- Transfer learning with **ResNet50** (ImageNet pretrained) for binary CN vs MCI classification
- **HD-BET** skull stripping on 3D NIfTI volumes from **ADNI**
- Multi-plane 2D slice extraction (axial, coronal, sagittal; slices 15 to 45; 224 x 224 RGB)
- Test-time augmentation (x5) and a tuned decision threshold (0.38)
- **Grad-CAM** explanations on the last convolutional block (`layer4`)
- Streamlit web interface for upload, prediction and visual explanation

## Results (validation set)

| Metric | Value |
|---|---|
| Balanced accuracy | 83.35% |
| AUC-ROC | 91.30% |
| Accuracy | 83.67% |
| CN recall | 73.08% |
| MCI recall | 93.63% |

| Model | Balanced accuracy | AUC |
|---|---|---|
| **ResNet50 (this project)** | **83.35%** | **91.30%** |
| MobileNetV3 | 83.26% | 91.12% |
| EfficientNet-B0 | 75.55% | - |

![Grad-CAM](assets/gradcam.png)
![Results](assets/results.png)

## Pipeline

```
ADNI 3D NIfTI -> HD-BET skull stripping -> 2D slice extraction (3 planes)
   -> ResNet50 (transfer learning) -> TTA x5 + threshold 0.38 -> Prediction + Grad-CAM -> Streamlit app
```

## Repository structure

```
.
├── app.py                    # Streamlit web app
├── requirements.txt
├── src/
│   ├── skull_strip_hdbet.py  # Step 1: HD-BET skull stripping
│   ├── extract_slices.py     # Step 2: 2D slice extraction
│   ├── train.py              # Step 3: model training
│   └── evaluate_gradcam.py   # Step 4: evaluation + Grad-CAM
├── notebooks/                # Colab notebook with outputs
├── sample_images/            # A few slices to try in the demo
└── assets/                   # Figures used in this README
```

## Run locally

```bash
git clone https://github.com/YOUR-USERNAME/mci-detection-resnet50.git
cd mci-detection-resnet50
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. The trained weights (`best_v2_model.pth`) are downloaded automatically from Hugging Face on first run, or place the file next to `app.py`.

## Reproduce the pipeline

You need ADNI access (https://adni.loni.usc.edu). Data is not included in this repository.

```bash
pip install hd-bet nibabel tqdm
python src/skull_strip_hdbet.py --src data/ADNI_3D_Nifti --dst data/ADNI_Clean_Selected_HDBET
python src/extract_slices.py    --hdbet data/ADNI_Clean_Selected_HDBET --out data/ADNI_2D_SLICES
python src/train.py             --slices data/ADNI_2D_SLICES --out models
python src/evaluate_gradcam.py  --slices data/ADNI_2D_SLICES --ckpt models/best_v2_model.pth --out results
```

## Training configuration

| Item | Setting |
|---|---|
| Backbone | ResNet50 (timm, ImageNet pretrained), dropout 0.5 |
| Optimiser | AdamW, lr 1e-4, OneCycleLR (max 1e-3) |
| Loss | Cross-entropy with label smoothing 0.1 |
| Regularisation | Gradient clipping 1.0, early stopping (patience 12) |
| Imbalance handling | WeightedRandomSampler |
| Inference | TTA x5, threshold 0.38 |

## Limitations

- Slice-level train/validation split, so slices from one subject may appear in both sets
- No external validation dataset
- Grad-CAM interpretation is qualitative
- 2D slices only; 3D context is not used

## Data and acknowledgement

Data used in preparation of this work were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI) database (adni.loni.usc.edu). ADNI data are not redistributed here.

## Author

**YOUR NAME** - MTech, YOUR COLLEGE  
[LinkedIn](https://linkedin.com/in/YOUR-ID) | your.email@example.com
