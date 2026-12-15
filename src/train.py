"""Pass 1 — train a classic ML model on hand-engineered leaf features.

This is your Kaggle Intro to ML course applied to real images:

    load images -> extract features -> train/val split -> fit model -> score

Run it from the project root:

    python src/train.py --data data --per-class 100

Start with a small --per-class while you confirm it works, then raise it.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# Make sibling modules importable whether you run this from the project root
# or from inside src/.
sys.path.append(str(Path(__file__).resolve().parent))
from features import build_feature_matrix  # noqa: E402
from preprocess import load_dataset  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Train a leaf-disease classifier.")
    parser.add_argument(
        "--data", default="data",
        help="Path to the dataset folder (class subdirectories inside).",
    )
    parser.add_argument(
        "--per-class", type=int, default=100,
        help="Max images to load per class. Keep small while developing.",
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2,
        help="Fraction of data held out for validation.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed, so your results are reproducible.",
    )
    args = parser.parse_args()

    # 1. Load images and their labels -------------------------------------
    print(f"Loading images from '{args.data}' (up to {args.per_class}/class)...")
    images, labels = load_dataset(args.data, per_class=args.per_class)
    if not images:
        sys.exit(
            f"No images found in '{args.data}'. Did you download the dataset?\n"
            "See data/README.md."
        )
    print(f"  loaded {len(images)} images across {len(set(labels))} classes")

    # 2. Turn images into a feature matrix --------------------------------
    print("Extracting features (color histogram + channel stats + edges)...")
    X = build_feature_matrix(images)
    y = np.array(labels)
    print(f"  feature matrix: {X.shape[0]} samples x {X.shape[1]} features")

    # 3. Train / validation split -----------------------------------------
    # stratify=y keeps the class balance the same in train and validation,
    # so the accuracy number isn't skewed by an unlucky split.
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )
    print(f"  train: {len(X_train)}   validation: {len(X_val)}")

    # 4. Train the model --------------------------------------------------
    print("Training RandomForest...")
    model = RandomForestClassifier(
        n_estimators=200, random_state=args.seed, n_jobs=-1
    )
    model.fit(X_train, y_train)

    # 5. Evaluate ---------------------------------------------------------
    preds = model.predict(X_val)
    acc = accuracy_score(y_val, preds)

    print("\n" + "=" * 48)
    print(f"  Validation accuracy: {acc:.1%}")
    print("=" * 48)

    # A dumb baseline to compare against: always guess the most common class.
    # If your model barely beats this, the features aren't pulling their weight.
    values, counts = np.unique(y_train, return_counts=True)
    baseline = counts.max() / counts.sum()
    print(f"  (most-common-class baseline: {baseline:.1%})")

    print("\nPer-class report:")
    print(classification_report(y_val, preds))

    print("Confusion matrix (rows = true, cols = predicted):")
    print("labels:", list(model.classes_))
    print(confusion_matrix(y_val, preds))


if __name__ == "__main__":
    main()
