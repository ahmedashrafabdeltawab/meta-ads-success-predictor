"""
train.py
--------
Train the Meta Ads Success CatBoostClassifier.

Pipeline:
    1. Generate (or load) the synthetic dataset.
    2. Train/test split.
    3. Stratified k-fold cross validation (ROC AUC).
    4. Fit the final CatBoostClassifier.
    5. Evaluate: accuracy, precision, recall, F1, ROC AUC + ROC curve,
       confusion matrix and feature importance.
    6. Persist everything into models/model.pkl and save the dataset CSV.

Run:  python train.py
"""

from __future__ import annotations

import os
import time

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from feature_engineering import (
    CATEGORICAL_COLUMNS,
    FEATURE_ORDER,
    TARGET,
    align_features,
    get_categorical_indices,
    label,
)
from synthetic_data import generate_synthetic_data
from utils import DATA_PATH, MODEL_PATH


def _load_or_generate(n_rows: int) -> pd.DataFrame:
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        if TARGET in df.columns and len(df) >= 1000:
            print(f"[data] Loaded existing dataset: {DATA_PATH} ({len(df):,} rows)")
            return df
    print(f"[data] Generating synthetic dataset ({n_rows:,} rows)...")
    df = generate_synthetic_data(n_rows)
    df.to_csv(DATA_PATH, index=False)
    print(f"[data] Saved dataset -> {DATA_PATH}")
    return df


def train(n_rows: int = 10000, seed: int = 42) -> dict:
    df = _load_or_generate(n_rows)

    X = align_features(df[FEATURE_ORDER])
    y = df[TARGET].astype(int).values
    cat_idx = get_categorical_indices()

    print(f"[data] Class balance: {np.bincount(y).tolist()} "
          f"(positive rate {y.mean():.1%})")

    # --- Train / test split ------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    common_params = dict(
        iterations=600,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3.0,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
    )

    # --- Cross validation --------------------------------------------------
    print("[cv] Running 5-fold stratified cross validation...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_scores: list[float] = []
    for fold, (tr, va) in enumerate(skf.split(X_train, y_train), start=1):
        model_cv = CatBoostClassifier(**common_params)
        train_pool = Pool(X_train.iloc[tr], y_train[tr], cat_features=cat_idx)
        val_pool = Pool(X_train.iloc[va], y_train[va], cat_features=cat_idx)
        model_cv.fit(train_pool, eval_set=val_pool)
        proba = model_cv.predict_proba(val_pool)[:, 1]
        auc = roc_auc_score(y_train[va], proba)
        cv_scores.append(auc)
        print(f"       fold {fold}: AUC = {auc:.4f}")
    print(f"[cv] Mean AUC = {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f})")

    # --- Final model -------------------------------------------------------
    print("[fit] Training final model on full training set...")
    model = CatBoostClassifier(**common_params)
    train_pool = Pool(X_train, y_train, cat_features=cat_idx)
    test_pool = Pool(X_test, y_test, cat_features=cat_idx)
    model.fit(train_pool, eval_set=test_pool)

    # --- Evaluation --------------------------------------------------------
    proba_test = model.predict_proba(test_pool)[:, 1]
    pred_test = (proba_test >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, pred_test)),
        "precision": float(precision_score(y_test, pred_test)),
        "recall": float(recall_score(y_test, pred_test)),
        "f1": float(f1_score(y_test, pred_test)),
        "roc_auc": float(roc_auc_score(y_test, proba_test)),
        "cv_auc_mean": float(np.mean(cv_scores)),
        "cv_auc_std": float(np.std(cv_scores)),
        "cv_scores": [float(s) for s in cv_scores],
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }

    print("\n[eval] Test set performance")
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        print(f"       {k:10s}: {metrics[k]:.4f}")

    fpr, tpr, _ = roc_curve(y_test, proba_test)
    cm = confusion_matrix(y_test, pred_test)

    importances = model.get_feature_importance(train_pool)
    fi = (pd.DataFrame({
        "feature": FEATURE_ORDER,
        "label": [label(f) for f in FEATURE_ORDER],
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True))

    # --- Persist bundle ----------------------------------------------------
    bundle = {
        "model": model,
        "metrics": metrics,
        "feature_order": FEATURE_ORDER,
        "cat_features": CATEGORICAL_COLUMNS,
        "feature_importance": fi,
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "confusion_matrix": cm.tolist(),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_rows": int(len(df)),
        "positive_rate": float(y.mean()),
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"\n[save] Model bundle -> {MODEL_PATH}")
    print("[done] Training complete.")
    return bundle


if __name__ == "__main__":
    train()
