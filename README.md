# Early Detection of Mild Cognitive Impairment (MCI) from Brain MRI using ResNet50 and Grad-CAM

An explainable deep learning system that classifies brain MRI slices as **Cognitively Normal (CN)** or **Mild Cognitive Impairment (MCI)** and highlights the regions that influenced the decision.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://mcionmri.streamlit.app/)

> **Live demo:** https://mcionmri.streamlit.app/ 
> Upload a skull-stripped brain MRI slice (try the images in `sample_images/`) and get the prediction with a Grad-CAM heat map.

> **Disclaimer:** Research prototype for education only. It is not a medical device and must not be used for clinical diagnosis.

---
## Publication

- Early Detection of Mild Cognitive Impairment from Structural MRI Using Deep Learning and Explainable AI
- J. Rajesh Surya, C. Kiran Mai, Madhu Bala Myneni
- Published in Proceedings of ICCVBIC 2026, IEEE.
- IEEE Xplore: (https://ieeexplore.ieee.org/abstract/document/11688487)
- DOI: 10.1109/ICCVBIC71195.2026.11688487

```
  title     = {Early Detection of Mild Cognitive Impairment from Structural MRI Using Deep Learning and Explainable AI},
  author    = {Surya, J. Rajesh surya, C. Kiran Mai and Madhu Bala Myneni},
  booktitle = {Proc. ICCVBIC},
  year      = {2026},
  publisher = {IEEE},
  doi       = {10.1109/ICCVBIC71195.2026.11688487}
}
```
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
## System Architecture of the work
![Results](assets/archictecture.png)
## HDBET Preprocessing
![Results](assets/hdbet.png)
## Confusion Matrix 
![Results](assets/results.png)
## AUC - ROC 
![Results](assets/AUCROC.png)
## GRAD - CAM 
![Grad-CAM](assets/Gradcam.png)
## Pipeline

```
ADNI 3D NIfTI -> HD-BET skull stripping -> 2D slice extraction (3 planes) -> ResNet50 (transfer learning) -> TTA x5 + threshold 0.38 -> Prediction + Grad-CAM -> Streamlit app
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
├── sample_images/            # A few slices to try in the demo
└── assets/                   # Figures used in this README
```


## Reproduce the pipeline

You need ADNI access (https://adni.loni.usc.edu). Data is not included in this repository.

```bash
pip install hd-bet nibabel tqdm
python src/skull_strip_hdbet.py --src data/ADNI_3D_Nifti --dst data/ADNI_Clean_Selected_HDBET
python src/extract_slices.py    --hdbet data/ADNI_Clean_Selected_HDBET --out data/ADNI_2D_SLICES
python src/train.py             --slices data/ADNI_2D_SLICES --out models
python src/evaluate_gradcam.py  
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












-----------------------------------------------------
You don't need to go to any site or log in to anything. You only need to open your own app link in a browser, the same link you use now.

What to do
The day before an interview, or a few hours before you send the link to a recruiter, open your app link in Edge. It looks like https://your-app-name.streamlit.app.
If the app has gone to sleep, you'll see a page saying "This app has gone to sleep due to inactivity" with a Yes, get this app back up! button. Click it.
Wait about 30 seconds to 1 minute. The page loads and the app starts again.
Upload one image from sample_images/ and check that you get the prediction and the Grad-CAM. If that works, the app is ready.

That one visit is all it takes. Each visit also resets the inactivity timer, so the app stays awake for the next day or so.

Why do this

A recruiter who clicks the link on a sleeping app sees the wake-up button and waits. It still works, but it looks slower and some people close the tab. If you wake it up first, the recruiter sees the app straight away.

Other options
Check it regularly: open the link once every 2 or 3 days while you're applying for jobs.
Tell the recruiter: you can add a line in the README: "If the app shows a sleep screen, click the button and wait 30 seconds."
Keep it always awake: an uptime monitor can ping the link every few hours. Many free services do this, such as UptimeRobot. You create a free account and add your app URL as a monitor. It's optional, so skip it if you'd rather not.
Watch for build errors: after any push to GitHub the app restarts. Open the link once to confirm it still works.


