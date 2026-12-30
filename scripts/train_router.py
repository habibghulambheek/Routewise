from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.preprocessing import StandardScaler

from routewise.features import (
    STAGE1_FEATURE_NAMES,
    STAGE2_FEATURE_NAMES,
    stage1_feature_vector,
    stage2_feature_vector,
)

SEED = 42
TRACES_PATH = Path("artifacts/benchmark_traces.parquet")
ARTIFACT_PATH = Path("artifacts/router_v1.joblib")
REPORT_PATH = Path("artifacts/router_eval_report.json")


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8) -> float:
    """Expected Calibration Error (lower is better)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            acc = y_true[mask].mean()
            conf = y_prob[mask].mean()
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def build_stage1_numeric(df: pd.DataFrame) -> np.ndarray:
    rows = [
        stage1_feature_vector(str(p), str(fmt))
        for p, fmt in zip(df["prompt"], df["expected_format"])
    ]
    return np.asarray(rows, dtype=np.float64)


def build_stage2_matrix(df: pd.DataFrame, stage1_probs: np.ndarray) -> np.ndarray:
    rows = [
        stage2_feature_vector(
            prompt=str(p),
            response_text=None if pd.isna(txt) else str(txt),
            expected_format=str(fmt),
            stage1_prob=float(prob),
            completion_tokens=None if pd.isna(tok) else int(tok),
        )
        for p, txt, fmt, prob, tok in zip(
            df["prompt"],
            df["local_text"],
            df["expected_format"],
            stage1_probs,
            df["local_completion_tokens"],
        )
    ]
    return np.asarray(rows, dtype=np.float64)


def simulate_escalation_curve(
    y_local: np.ndarray,
    y_cloud: np.ndarray,
    scores: np.ndarray,
    rates: List[float],
    n_random_seeds: int = 200,
) -> List[Dict[str, float]]:
    """Compare router vs. random escalation at fixed cloud escalation rates."""
    n = len(y_local)
    order = np.argsort(scores)  # lowest P(local_correct) escalated first
    rng = np.random.default_rng(SEED)
    results = []

    for rate in rates:
        k = int(round(rate * n))
        escalate_mask = np.zeros(n, dtype=bool)
        if k > 0:
            escalate_mask[order[:k]] = True
        router_acc = float(np.where(escalate_mask, y_cloud, y_local).mean())

        rand_accs = []
        for _ in range(n_random_seeds):
            idx = rng.choice(n, size=k, replace=False) if k > 0 else np.array([], dtype=int)
            rmask = np.zeros(n, dtype=bool)
            rmask[idx] = True
            rand_accs.append(np.where(rmask, y_cloud, y_local).mean())

        results.append(
            {
                "escalation_rate": round(k / n, 3),
                "router_acc": round(router_acc, 4),
                "random_acc": round(float(np.mean(rand_accs)), 4),
                "gain_over_random": round(router_acc - float(np.mean(rand_accs)), 4),
            }
        )
    return results


def length_keyword_heuristic_score(df: pd.DataFrame) -> np.ndarray:
    """Simple baseline: lower score = more likely to escalate to cloud."""
    scores = []
    for p, fmt in zip(df["prompt"], df["expected_format"]):
        feats = dict(zip(STAGE1_FEATURE_NAMES, stage1_feature_vector(str(p), str(fmt))))
        # Penalize code/MCQ/long prompts
        risk = (
            0.5 * feats["has_code_markers"]
            + 0.4 * feats["has_mcq_options"]
            + min(1.0, feats["char_len"] / 800.0) * 0.3
        )
        scores.append(1.0 - risk)
    return np.asarray(scores, dtype=np.float64)


def pick_threshold_for_rate(probs: np.ndarray, target_escalation_rate: float) -> float:
    return float(np.quantile(probs, target_escalation_rate))


def main() -> None:
    if not TRACES_PATH.exists():
        raise FileNotFoundError(f"Missing {TRACES_PATH}. Run the offline sweep first.")

    df = pd.read_parquet(TRACES_PATH).reset_index(drop=True)
    df["local_correct"] = df["local_correct"].astype(int)
    df["cloud_correct"] = df["cloud_correct"].astype(int)
    df["strat_key"] = df["category"].astype(str) + "_" + df["local_correct"].astype(str)

    # 60% train (240) / 20% val (80) / 20% test (80)
    train_val_df, test_df = train_test_split(
        df, test_size=0.20, random_state=SEED, stratify=df["strat_key"]
    )
    train_df, val_df = train_test_split(
        train_val_df, test_size=0.25, random_state=SEED, stratify=train_val_df["strat_key"]
    )

    y_train = train_df["local_correct"].to_numpy()
    y_val = val_df["local_correct"].to_numpy()
    y_test = test_df["local_correct"].to_numpy()
    y_test_cloud = test_df["cloud_correct"].to_numpy()

    # --- Stage 1: Pre-Router (Prompt Only) ---
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=1500,
        min_df=2,
        sublinear_tf=True,
    )
    X1_text_train = tfidf.fit_transform(train_df["prompt"].astype(str))
    X1_text_val = tfidf.transform(val_df["prompt"].astype(str))
    X1_text_test = tfidf.transform(test_df["prompt"].astype(str))

    scaler1 = StandardScaler()
    X1_num_train = scaler1.fit_transform(build_stage1_numeric(train_df))
    X1_num_val = scaler1.transform(build_stage1_numeric(val_df))
    X1_num_test = scaler1.transform(build_stage1_numeric(test_df))

    X1_train = hstack([X1_text_train, csr_matrix(X1_num_train)]).tocsr()
    X1_val = hstack([X1_text_val, csr_matrix(X1_num_val)]).tocsr()
    X1_test = hstack([X1_text_test, csr_matrix(X1_num_test)]).tocsr()

    base_s1 = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)
    clf_s1 = CalibratedClassifierCV(estimator=base_s1, method="sigmoid", cv=5)

    # Out-of-fold probabilities for leak-free Stage 2 training
    s1_oof_train = cross_val_predict(
        clf_s1, X1_train, y_train, cv=5, method="predict_proba"
    )[:, 1]
    clf_s1.fit(X1_train, y_train)
    s1_val_prob = clf_s1.predict_proba(X1_val)[:, 1]
    s1_test_prob = clf_s1.predict_proba(X1_test)[:, 1]

    # --- Stage 2: Post-Verifier (Stage 1 Prob + Local Response Signals) ---
    scaler2 = StandardScaler()
    X2_train = scaler2.fit_transform(build_stage2_matrix(train_df, s1_oof_train))
    X2_val = scaler2.transform(build_stage2_matrix(val_df, s1_val_prob))
    X2_test = scaler2.transform(build_stage2_matrix(test_df, s1_test_prob))

    base_s2 = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)
    clf_s2 = CalibratedClassifierCV(estimator=base_s2, method="sigmoid", cv=5)
    clf_s2.fit(X2_train, y_train)
    s2_val_prob = clf_s2.predict_proba(X2_val)[:, 1]
    s2_test_prob = clf_s2.predict_proba(X2_test)[:, 1]

    # Choose default runtime thresholds on validation split:
    # - Stage 1 direct cloud escalation for bottom 20% confidence prompts
    # - Stage 2 post-verification escalation for bottom 35% confidence responses
    tau_stage1 = pick_threshold_for_rate(s1_val_prob, 0.20)
    tau_stage2 = pick_threshold_for_rate(s2_val_prob, 0.35)

    # --- Evaluation on Held-Out Test Set (n=80) ---
    rates = [0.20, 0.35, 0.50]
    s1_curve = simulate_escalation_curve(y_test, y_test_cloud, s1_test_prob, rates)
    s2_curve = simulate_escalation_curve(y_test, y_test_cloud, s2_test_prob, rates)
    heur_curve = simulate_escalation_curve(
        y_test, y_test_cloud, length_keyword_heuristic_score(test_df), rates
    )

    metrics = {
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "baselines_test": {
            "always_local_acc": round(float(y_test.mean()), 4),
            "always_cloud_acc": round(float(y_test_cloud.mean()), 4),
            "oracle_ceiling_acc": round(float(np.maximum(y_test, y_test_cloud).mean()), 4),
        },
        "stage1_test": {
            "roc_auc": round(float(roc_auc_score(y_test, s1_test_prob)), 4),
            "brier": round(float(brier_score_loss(y_test, s1_test_prob)), 4),
            "ece": round(compute_ece(y_test, s1_test_prob), 4),
            "curve": s1_curve,
        },
        "stage2_test": {
            "roc_auc": round(float(roc_auc_score(y_test, s2_test_prob)), 4),
            "brier": round(float(brier_score_loss(y_test, s2_test_prob)), 4),
            "ece": round(compute_ece(y_test, s2_test_prob), 4),
            "curve": s2_curve,
        },
        "heuristic_test": {"curve": heur_curve},
        "default_thresholds": {
            "tau_stage1": round(tau_stage1, 4),
            "tau_stage2": round(tau_stage2, 4),
        },
    }

    # --- Export Runtime Artifact ---
    artifact = {
        "version": "v1",
        "stage1_feature_names": STAGE1_FEATURE_NAMES,
        "stage2_feature_names": STAGE2_FEATURE_NAMES,
        "stage1_tfidf": tfidf,
        "stage1_scaler": scaler1,
        "stage1_clf": clf_s1,
        "stage2_scaler": scaler2,
        "stage2_clf": clf_s2,
        "tau_stage1": tau_stage1,
        "tau_stage2": tau_stage2,
    }
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, ARTIFACT_PATH, compress=3)
    REPORT_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    size_kb = ARTIFACT_PATH.stat().st_size / 1024.0
    print(f"Saved {ARTIFACT_PATH} ({size_kb:.1f} KB)")
    print(f"Saved {REPORT_PATH}\n")

    print("=== Held-Out Test Set (n=80) ===")
    print("Baselines:", metrics["baselines_test"])
    print(
        f"Stage 1 (Pre-Router)   -> AUC: {metrics['stage1_test']['roc_auc']} | "
        f"Brier: {metrics['stage1_test']['brier']} | ECE: {metrics['stage1_test']['ece']}"
    )
    print(
        f"Stage 2 (Post-Verifier)-> AUC: {metrics['stage2_test']['roc_auc']} | "
        f"Brier: {metrics['stage2_test']['brier']} | ECE: {metrics['stage2_test']['ece']}"
    )
    print(f"Default Thresholds     -> tau_stage1={tau_stage1:.3f}, tau_stage2={tau_stage2:.3f}\n")

    print("Escalation Rate Comparison (Test Set Accuracy):")
    print(f"{'Rate':>6s} | {'Random':>8s} | {'Heuristic':>9s} | {'Stage 1':>8s} | {'Stage 2':>8s}")
    print("-" * 52)
    for r_s1, r_s2, r_h in zip(s1_curve, s2_curve, heur_curve):
        print(
            f"{r_s1['escalation_rate']:6.2f} | "
            f"{r_s1['random_acc']:8.4f} | "
            f"{r_h['router_acc']:9.4f} | "
            f"{r_s1['router_acc']:8.4f} | "
            f"{r_s2['router_acc']:8.4f}"
        )


if __name__ == "__main__":
    main()
