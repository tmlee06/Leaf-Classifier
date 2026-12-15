# 🌿 Leaf Disease Classifier

Classifying plant leaves as healthy or diseased from a photo — built as a
hands-on bridge between classic **image processing** and **machine learning**.

The project is intentionally done in **two passes** so you can *see* why
deep learning took over computer vision:

1. **Pass 1 — Classic ML.** Hand-engineer simple features from each image
   (color histograms, edge density, per-channel stats) and train a plain
   scikit-learn model. No GPU, runs on a laptop.
2. **Pass 2 — CNN.** Replace the hand-made features with a small convolutional
   network (or a fine-tuned pretrained one) and compare the accuracy.

## Dataset

[PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
— ~54,000 labeled leaf images across healthy and diseased classes.

Download it from Kaggle into `data/` (see [`data/README.md`](data/README.md)).
The images themselves are **not** committed to git.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Project layout

```
leaf-classifier/
├── notebooks/
│   └── 01_explore.ipynb   # load + display images, first look at the data
├── src/
│   ├── preprocess.py      # load, resize, normalize images
│   └── features.py        # color histograms, edge density, channel stats
└── data/                  # dataset lives here (git-ignored)
```

## Results

> Fill this in as you go — this table is the heart of your portfolio story.

| Approach | Features | Model | Accuracy |
|----------|----------|-------|----------|
| Pass 1   | color histogram + edges | RandomForest | _TBD_ |
| Pass 2   | learned (CNN) | small CNN | _TBD_ |

## What I learned

> A few honest sentences here at the end go a long way. What surprised you?
> Where did the classic features fall short? That's the interesting part.
