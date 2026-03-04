# 🛰️ Satellite Terrain Classifier

A deep learning app that classifies satellite image patches into 10 terrain types and shows you *where* in the image the model is looking when it makes a decision.

Built with PyTorch (ResNet50 transfer learning), Streamlit, and Grad-CAM. Trained on the EuroSAT dataset — 27,000 real ESA Sentinel-2 satellite images. Framed around defence and aerospace intelligence use cases.

![Accuracy](https://img.shields.io/badge/Test%20Accuracy-98.5%25-00ff88?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red?style=flat-square)

---

## What it does

Upload a satellite image patch and the app will:
- Classify it into one of 10 terrain types (forest, highway, industrial zone, river, etc.)
- Show a Grad-CAM heatmap overlaid on the image so you can see what the model focused on
- Give a confidence score with a warning if the model isn't sure
- Show a strategic defence context note explaining why that terrain type matters operationally
- Let you download a full PDF mission report of your analysis

There's also a Model Evaluation page with a confusion matrix and per-class accuracy breakdown on the test set.

---

## The model

ResNet50 pretrained on ImageNet, with the last two residual blocks and classifier head unfrozen for fine-tuning. I added a dropout layer and an expanded classifier head to reduce overfitting, and trained with data augmentation (random flips, rotations up to 45°, colour jitter) so it generalises better to real-world images beyond the clean EuroSAT patches.

Final test accuracy: **98.5%** across all 10 classes.

The trickiest part during development was a class index mismatch — the dataset had an extra nested folder in the directory structure, which caused the model to map everything to class 0 (Annual Crop) regardless of input. Took a while to catch.

---

## Terrain classes

Annual Crop · Forest · Herbaceous Vegetation · Highway · Industrial · Pasture · Permanent Crop · Residential · River · Sea/Lake

---

## Stack

PyTorch, torchvision, Streamlit, Grad-CAM, OpenCV, ReportLab, scikit-learn. Trained on an RTX 3050 with CUDA 12.7.

---

## Setup

**1. Clone and create a virtual environment**

```bash
git clone https://github.com/saumyadatt/satellite-terrain-classifier.git
cd satellite-terrain-classifier
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

**2. Install dependencies**

```bash
# With GPU (CUDA 12.4)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# CPU only
pip install torch torchvision

pip install streamlit scikit-learn numpy matplotlib pillow tqdm grad-cam opencv-python-headless reportlab
```

**3. Download the dataset**

Download EuroSAT from [madm.dfki.de](https://madm.dfki.de/files/sentinel/EuroSAT.zip) and extract it so the structure looks like this:

```
data/EuroSAT/
    AnnualCrop/
    Forest/
    HerbaceousVegetation/
    Highway/
    Industrial/
    Pasture/
    PermanentCrop/
    Residential/
    River/
    SeaLake/
```

Make sure the 10 class folders sit directly inside `EuroSAT/` — not inside a nested subfolder.

**4. Train the model**

```bash
python src/train.py
```

Takes around 15–20 minutes on a mid-range GPU. Saves the best model to `models/best_model.pth`.

**5. Run the app**

```bash
streamlit run app.py
```

---

## Project structure

```
satellite-classifier/
├── app.py              # Streamlit app
├── src/
│   ├── dataset.py      # Data loading and augmentation
│   ├── model.py        # ResNet50 setup
│   ├── train.py        # Training loop
│   └── gradcam.py      # Grad-CAM implementation
├── models/             # Saved weights (not in git)
├── data/               # Dataset (not in git)
└── notebooks/
```

---

## Dataset

[EuroSAT](https://github.com/phelber/EuroSAT) — land use classification dataset from ESA Sentinel-2 satellite imagery. 27,000 images across 10 classes.

> Helber et al., "EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification", IEEE JSTARS 2019.

---

**Saumya Datt** · B.Tech AI & Data Science  
[GitHub](https://github.com/saumyadatt) · [LinkedIn](https://www.linkedin.com/in/saumya-datt-bbb037324/)
