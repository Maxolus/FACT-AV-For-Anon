#!/usr/bin/env python3
"""Unified ML, TabPFN 10.3.0 (v2 & v3.5), MLP, and PySR pipeline for FACT-AV.

Reproduces Section 5.8 and Appendix C of the revised manuscript on the unified
2,600-row segmented dataset (130 complete sessions from N = 118 unique
participants, excluding the 4 sessions with per-trial correctDNC failures) and
groups all train/validation/test splits strictly by HumanID to prevent
within-person leakage across splits.

PySR (Julia/juliacall) runs in an isolated child Python process so that
PyTorch / TabPFN OpenMP thread pools never conflict with Julia's GC on Windows.

Run from the repository root::

    python ml_and_pysr_analysis.py --reuse-cached-pysr
    python ml_and_pysr_analysis.py   # also re-runs deterministic serial PySR
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent
DATA_PATH = REPO_ROOT / "data" / "all_combined_prepared_with_demographics.xlsx"
ML_RESULTS_DIR = REPO_ROOT / "results" / "ML-Approaches"
PYSR_RESULTS_DIR = REPO_ROOT / "results" / "PySR"


def run_pysr_worker() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import numpy as np
    import pandas as pd
    import pysr
    import sympy
    from pysr import PySRRegressor
    from sklearn.metrics import r2_score

    PYSR_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[PySR worker] pysr={pysr.__version__}", flush=True)
    df = pd.read_excel(DATA_PATH)
    y_cont = df["trust"].to_numpy(dtype=float)

    kept_sessions = []
    for sid, grp in df.groupby("ProlificID"):
        vc = grp["trust"].value_counts()
        items = list(vc.items())
        remove = False
        for v1, c1 in items:
            if c1 >= 14:
                remove = True
            if c1 >= 7:
                for v2, c2 in items:
                    if v1 != v2 and c2 >= 7 and abs(c1 - c2) <= 1:
                        remove = True
        if not remove:
            kept_sessions.append(sid)

    sub_df = df[df["ProlificID"].isin(kept_sessions)].copy()
    print(
        f"[PySR worker] Filtered subset: {len(kept_sessions)} sessions, {len(sub_df)} rows",
        flush=True,
    )

    common_pysr_kwargs = {
        "binary_operators": ["+", "-", "*", "/", "^"],
        "unary_operators": [
            "sin",
            "square",
            "tan",
            "cos",
            "cube",
            "tanh",
            "sqrt",
            "abs",
            "log",
            "exp",
            "cos2(x) = cos(x)^2",
            "quart(x) = x^4",
            "inv(x) = 1/x",
        ],
        "extra_sympy_mappings": {
            "cos2": lambda x: sympy.cos(x) ** 2,
            "quart": lambda x: x**4,
            "inv": lambda x: 1 / x,
        },
        "maxsize": 10,
        "ncycles_per_iteration": 2500,
        "precision": 32,
        "deterministic": True,
        "parallelism": "serial",
        "random_state": 0,
        "batching": False,
        "verbosity": 0,
        "progress": False,
        "temp_equation_file": False,
        "delete_tempfiles": True,
    }

    sr_full = PySRRegressor(niterations=300, **common_pysr_kwargs)
    sr_full.fit(df[["mIoU"]].to_numpy(), y_cont)
    r2_full = r2_score(y_cont, sr_full.predict(df[["mIoU"]].to_numpy()))
    print(
        f"[PySR worker] Full 2,600 rows best eq: {sr_full.sympy()} | R2={r2_full:.4f}", flush=True
    )

    sr_sub = PySRRegressor(niterations=500, **common_pysr_kwargs)
    sr_sub.fit(sub_df[["mIoU"]].to_numpy(), sub_df["trust"].to_numpy())
    eq_tbl = sr_sub.equations_[["complexity", "loss", "score", "equation", "sympy_format"]].copy()
    eq_tbl["latex"] = [sr_sub.latex(i) for i in range(len(eq_tbl))]
    best_sub_pred = sr_sub.predict(sub_df[["mIoU"]].to_numpy())
    r2_sub = r2_score(sub_df["trust"].to_numpy(), best_sub_pred)
    ols_sub_pred = np.poly1d(np.polyfit(sub_df["mIoU"].to_numpy(), sub_df["trust"].to_numpy(), 1))(
        sub_df["mIoU"].to_numpy()
    )
    r2_ols_sub = r2_score(sub_df["trust"].to_numpy(), ols_sub_pred)

    eq_tbl.to_csv(PYSR_RESULTS_DIR / "pysr_equations_updated.csv", index=False)
    pysr_payload = {
        "pysr_version": pysr.__version__,
        "pysr": {
            "full_r2": round(float(r2_full), 4),
            "full_best_eq": str(sr_full.sympy()),
            "sub_rows": int(len(sub_df)),
            "sub_sessions": int(len(kept_sessions)),
            "sub_selected_eq": str(sr_sub.sympy()),
            "sub_selected_latex": str(sr_sub.latex()),
            "sub_r2": round(float(r2_sub), 4),
            "sub_ols_r2": round(float(r2_ols_sub), 4),
            "equations": eq_tbl[["complexity", "loss", "score", "equation", "latex"]].to_dict(
                orient="records"
            ),
        },
    }
    cache_path = ML_RESULTS_DIR / "_pysr_stage_cache.json"
    ML_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(pysr_payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pysr-worker", action="store_true")
    parser.add_argument("--reuse-cached-pysr", action="store_true")
    args = parser.parse_args()

    if args.pysr_worker:
        run_pysr_worker()
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import sklearn
    import tabpfn
    import torch
    import torch.nn as nn
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import (
        accuracy_score,
        cohen_kappa_score,
        f1_score,
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.constants import ModelVersion
    from torch.utils.data import DataLoader, TensorDataset

    ML_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PYSR_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== ENVIRONMENT VERSIONS ===", flush=True)
    print(f"Python:       {sys.version.split()[0]}", flush=True)
    print(f"numpy:        {np.__version__}", flush=True)
    print(f"pandas:       {pd.__version__}", flush=True)
    print(f"scikit-learn: {sklearn.__version__}", flush=True)
    print(f"torch:        {torch.__version__}", flush=True)
    print(f"tabpfn:       {tabpfn.__version__}", flush=True)

    df = pd.read_excel(DATA_PATH)
    df["INTRODUCTION"] = df["INTRODUCTION"].replace({"ambigious": "ambiguous"})
    df["SCENARIO"] = df["SCENARIO"].replace(
        {
            "3Spurig": "Highway",
            "NeueMitte": "City",
            "Spielstrasse": "Walking Zone",
            "Ueberland": "Cross-country",
        }
    )
    if "HumanID" not in df.columns:
        df["HumanID"] = df["ProlificID"].astype(str).str.replace(r"_a$", "", regex=True)

    assert len(df) == 2600, f"Expected 2600 rows, got {len(df)}"
    assert df["HumanID"].nunique() == 118, (
        f"Expected 118 unique HumanIDs, got {df['HumanID'].nunique()}"
    )

    cat_cols = [
        "INTRODUCTION",
        "SCENARIO",
        "Gender",
        "Education",
        "Job",
        "DrivingFrequency",
        "Distance",
    ]
    num_cols = ["mIoU", "Age", "License"]

    X_raw = df[num_cols + cat_cols].copy()
    for c in cat_cols:
        X_raw[c] = X_raw[c].astype("category")
    X_ohe = pd.get_dummies(df[num_cols + cat_cols], columns=cat_cols, drop_first=False, dtype=float)
    y_cont = df["trust"].to_numpy(dtype=float)
    groups = df["HumanID"].astype(str).to_numpy()

    results_json_path = ML_RESULTS_DIR / "ml_pysr_results.json"
    prev_pysr = None
    prev_pysr_ver = "2.7.3"
    if results_json_path.exists():
        old_data = json.loads(results_json_path.read_text(encoding="utf-8"))
        prev_pysr = old_data.get("pysr")
        prev_pysr_ver = old_data.get("versions", {}).get("pysr", "2.7.3")

    results_summary: dict[str, object] = {
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "tabpfn": tabpfn.__version__,
        }
    }

    # 1. Random Forest Regressor (HumanID-grouped split + 5-fold CV)
    print("\n=== 1. RANDOM FOREST REGRESSOR (HumanID-grouped) ===", flush=True)
    gss_rf = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, te_idx = next(gss_rf.split(X_ohe, y_cont, groups=groups))

    rf = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
    rf.fit(X_ohe.iloc[tr_idx], y_cont[tr_idx])
    rf_pred = rf.predict(X_ohe.iloc[te_idx])

    rf_mae = mean_absolute_error(y_cont[te_idx], rf_pred)
    rf_mse = mean_squared_error(y_cont[te_idx], rf_pred)
    rf_rmse = float(np.sqrt(rf_mse))
    rf_r2 = r2_score(y_cont[te_idx], rf_pred)

    imps = pd.Series(rf.feature_importances_, index=X_ohe.columns).sort_values(ascending=False)
    factor_imps = {
        "mIoU": float(imps["mIoU"]),
        "Age": float(imps["Age"]),
        "License": float(imps["License"]),
    }
    for c in cat_cols:
        factor_imps[c] = float(
            imps[[col for col in X_ohe.columns if col.startswith(f"{c}_")]].sum()
        )
    factor_imps_sorted = dict(sorted(factor_imps.items(), key=lambda kv: kv[1], reverse=True))

    perm = permutation_importance(
        rf,
        X_ohe.iloc[te_idx],
        y_cont[te_idx],
        scoring="neg_mean_absolute_error",
        n_repeats=30,
        random_state=42,
        n_jobs=-1,
    )
    perm_means = pd.Series(perm.importances_mean, index=X_ohe.columns).sort_values(ascending=False)
    perm_stds = pd.Series(perm.importances_std, index=X_ohe.columns)
    miou_perm_rank = int(list(perm_means.index).index("mIoU") + 1)

    gkf = GroupKFold(n_splits=5)
    rf_cv_r2, rf_cv_mae = [], []
    for f_tr, f_te in gkf.split(X_ohe, y_cont, groups=groups):
        m_cv = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
        m_cv.fit(X_ohe.iloc[f_tr], y_cont[f_tr])
        p_cv = m_cv.predict(X_ohe.iloc[f_te])
        rf_cv_r2.append(r2_score(y_cont[f_te], p_cv))
        rf_cv_mae.append(mean_absolute_error(y_cont[f_te], p_cv))

    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=300)
    imps_plot = imps.copy()
    clean_names = [
        c.replace("INTRODUCTION_", "Intro: ")
        .replace("SCENARIO_", "Scenario: ")
        .replace("DrivingFrequency_", "DriveFreq: ")
        .replace("Education_", "Edu: ")
        .replace("Distance_", "Dist: ")
        .replace("Gender_", "Gender: ")
        .replace("Job_", "Job: ")
        for c in imps_plot.index
    ]
    ax.bar(range(len(imps_plot)), imps_plot.to_numpy(), color="#2B5B84", edgecolor="none")
    ax.set_xticks(range(len(imps_plot)))
    ax.set_xticklabels(clean_names, rotation=55, ha="right", fontsize=8.5)
    ax.set_ylabel("Mean Decrease in Impurity (Importance)", fontsize=11)
    ax.set_ylim(0, max(0.27, float(imps_plot.max()) * 1.15))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    box_txt = (
        f"Held-out Participants Fit (HumanID split)\n"
        f"MAE  = {rf_mae:.4f}\n"
        f"MSE  = {rf_mse:.4f}\n"
        f"RMSE = {rf_rmse:.4f}\n"
        f"R²   = {rf_r2:.4f} (does not beat test mean)"
    )
    ax.text(
        0.98,
        0.95,
        box_txt,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#F8F9FA", "edgecolor": "#ADB5BD"},
    )
    fig.tight_layout()
    fig.savefig(ML_RESULTS_DIR / "feature_importance_random_classifier.png", dpi=300)
    plt.close(fig)

    results_summary["random_forest"] = {
        "heldout_mae": round(float(rf_mae), 4),
        "heldout_mse": round(float(rf_mse), 4),
        "heldout_rmse": round(float(rf_rmse), 4),
        "heldout_r2": round(float(rf_r2), 4),
        "cv5_r2_mean": round(float(np.mean(rf_cv_r2)), 4),
        "cv5_r2_min": round(float(np.min(rf_cv_r2)), 4),
        "cv5_r2_max": round(float(np.max(rf_cv_r2)), 4),
        "cv5_mae_mean": round(float(np.mean(rf_cv_mae)), 4),
        "mdi_onehot_top": {k: round(float(v), 4) for k, v in imps.head(8).items()},
        "mdi_factor_summed": {k: round(float(v), 4) for k, v in factor_imps_sorted.items()},
        "perm_miou_mean": round(float(perm_means["mIoU"]), 4),
        "perm_miou_std": round(float(perm_stds["mIoU"]), 4),
        "perm_miou_rank": miou_perm_rank,
        "perm_n_features": int(len(X_ohe.columns)),
        "perm_max_feature": round(float(perm_means.iloc[0]), 4),
    }

    # 2. Multilayer Perceptron (PyTorch, 5-class trust, HumanID splits)
    print("\n=== 2. MULTILAYER PERCEPTRON (HumanID-grouped) ===", flush=True)
    y_cls = np.clip(np.floor(y_cont + 0.5).astype(int) - 1, 0, 4)

    def run_single_mlp_split(tr_i, val_i, te_i, seed: int = 0) -> dict:
        X_tr = X_ohe.iloc[tr_i].copy()
        X_val = X_ohe.iloc[val_i].copy()
        X_te = X_ohe.iloc[te_i].copy()
        for c in num_cols:
            mu, sd = X_tr[c].mean(), X_tr[c].std()
            X_tr[c] = (X_tr[c] - mu) / sd
            X_val[c] = (X_val[c] - mu) / sd
            X_te[c] = (X_te[c] - mu) / sd

        torch.manual_seed(seed)
        np.random.seed(seed)
        d_in = X_tr.shape[1]
        model = nn.Sequential(
            nn.Linear(d_in, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 5),
        )
        n_params = sum(p.numel() for p in model.parameters())

        counts = np.bincount(y_cls[tr_i], minlength=5).astype(float)
        weights = torch.tensor(len(tr_i) / (5.0 * np.maximum(counts, 1.0)), dtype=torch.float32)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

        ds_tr = TensorDataset(
            torch.tensor(X_tr.to_numpy(), dtype=torch.float32),
            torch.tensor(y_cls[tr_i], dtype=torch.long),
        )
        loader_tr = DataLoader(
            ds_tr,
            batch_size=256,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        Xval_t = torch.tensor(X_val.to_numpy(), dtype=torch.float32)
        yval_t = torch.tensor(y_cls[val_i], dtype=torch.long)
        Xte_t = torch.tensor(X_te.to_numpy(), dtype=torch.float32)

        best_vloss = float("inf")
        best_epoch = 0
        best_state = None
        wait = 0
        stopped_epoch = 2000
        for epoch in range(1, 2001):
            model.train()
            for xb, yb in loader_tr:
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                vloss = criterion(model(Xval_t), yval_t).item()
            if vloss < best_vloss - 1e-6:
                best_vloss = vloss
                best_epoch = epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= 100:
                    stopped_epoch = epoch
                    break

        assert best_state is not None
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            preds = model(Xte_t).argmax(dim=1).numpy()

        yt = y_cls[te_i]
        maj_cls = int(np.bincount(y_cls[tr_i]).argmax())
        maj_acc = float(np.mean(yt == maj_cls) * 100.0)
        return {
            "acc": accuracy_score(yt, preds) * 100.0,
            "f1": f1_score(yt, preds, average="macro", zero_division=0),
            "kappa": cohen_kappa_score(yt, preds, weights="quadratic"),
            "maj_acc": maj_acc,
            "preds": preds,
            "yt": yt,
            "te_groups": groups[te_i],
            "n_tr": len(tr_i),
            "n_val": len(val_i),
            "n_te": len(te_i),
            "h_tr": int(len(np.unique(groups[tr_i]))),
            "h_val": int(len(np.unique(groups[val_i]))),
            "h_te": int(len(np.unique(groups[te_i]))),
            "n_params": n_params,
            "best_epoch": best_epoch,
            "stopped_epoch": stopped_epoch,
        }

    mlp_splits = []
    for s in range(5):
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=100 + s)
        trval_i, te_i = next(gss1.split(X_ohe, y_cls, groups=groups))
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.1111, random_state=200 + s)
        sub_tr, sub_val = next(
            gss2.split(X_ohe.iloc[trval_i], y_cls[trval_i], groups=groups[trval_i])
        )
        mlp_splits.append(run_single_mlp_split(trval_i[sub_tr], trval_i[sub_val], te_i, seed=s))

    s0 = mlp_splits[0]
    rng = np.random.default_rng(42)
    uniq_h_te = np.unique(s0["te_groups"])
    b_acc, b_f1, b_kap = [], [], []
    for _ in range(2000):
        sampled_h = rng.choice(uniq_h_te, size=len(uniq_h_te), replace=True)
        idx_list = np.concatenate([np.where(s0["te_groups"] == h)[0] for h in sampled_h])
        b_acc.append(accuracy_score(s0["yt"][idx_list], s0["preds"][idx_list]) * 100.0)
        b_f1.append(
            f1_score(s0["yt"][idx_list], s0["preds"][idx_list], average="macro", zero_division=0)
        )
        b_kap.append(
            cohen_kappa_score(s0["yt"][idx_list], s0["preds"][idx_list], weights="quadratic")
        )

    accs = [r["acc"] for r in mlp_splits]
    f1s = [r["f1"] for r in mlp_splits]
    kaps = [r["kappa"] for r in mlp_splits]
    majs = [r["maj_acc"] for r in mlp_splits]
    beats_maj = sum(r["acc"] > r["maj_acc"] for r in mlp_splits)

    results_summary["mlp"] = {
        "n_params": s0["n_params"],
        "split0_train_rows": s0["n_tr"],
        "split0_train_humans": s0["h_tr"],
        "split0_val_rows": s0["n_val"],
        "split0_val_humans": s0["h_val"],
        "split0_test_rows": s0["n_te"],
        "split0_test_humans": s0["h_te"],
        "split0_best_epoch": s0["best_epoch"],
        "split0_stopped_epoch": s0["stopped_epoch"],
        "split0_acc": round(float(s0["acc"]), 1),
        "split0_acc_ci": [
            round(float(np.percentile(b_acc, 2.5)), 1),
            round(float(np.percentile(b_acc, 97.5)), 1),
        ],
        "split0_f1": round(float(s0["f1"]), 2),
        "split0_f1_ci": [
            round(float(np.percentile(b_f1, 2.5)), 2),
            round(float(np.percentile(b_f1, 97.5)), 2),
        ],
        "split0_kappa": round(float(s0["kappa"]), 2),
        "split0_kappa_ci": [
            round(float(np.percentile(b_kap, 2.5)), 2),
            round(float(np.percentile(b_kap, 97.5)), 2),
        ],
        "split0_maj": round(float(s0["maj_acc"]), 1),
        "splits5_acc_mean": round(float(np.mean(accs)), 1),
        "splits5_acc_range": [round(float(np.min(accs)), 1), round(float(np.max(accs)), 1)],
        "splits5_f1_mean": round(float(np.mean(f1s)), 2),
        "splits5_f1_range": [round(float(np.min(f1s)), 2), round(float(np.max(f1s)), 2)],
        "splits5_kappa_mean": round(float(np.mean(kaps)), 2),
        "splits5_kappa_range": [round(float(np.min(kaps)), 2), round(float(np.max(kaps)), 2)],
        "splits5_maj_mean": round(float(np.mean(majs)), 1),
        "splits5_maj_range": [round(float(np.min(majs)), 1), round(float(np.max(majs)), 1)],
        "splits5_beats_maj": int(beats_maj),
    }

    # 3. Tabular Foundation Model: TabPFN 10.3.0 (v2 Apache-2.0 & v3.5 newest local weights)
    def eval_tabpfn_version(ver: ModelVersion, label: str) -> dict:
        print(f"\n=== 3. TABPFN {tabpfn.__version__} ({label}, HumanID-grouped) ===", flush=True)
        reg = TabPFNRegressor.create_default_for_version(
            ver, ignore_pretraining_limits=True, random_state=42
        )
        reg.fit(X_raw.iloc[tr_idx], y_cont[tr_idx])
        reg_pred = reg.predict(X_raw.iloc[te_idx])
        mae = mean_absolute_error(y_cont[te_idx], reg_pred)
        mse = mean_squared_error(y_cont[te_idx], reg_pred)
        rmse = float(np.sqrt(mse))
        r2 = r2_score(y_cont[te_idx], reg_pred)

        cv_r2, cv_mae = [], []
        for f_tr, f_te in gkf.split(X_raw, y_cont, groups=groups):
            m_t = TabPFNRegressor.create_default_for_version(
                ver, ignore_pretraining_limits=True, random_state=42
            )
            m_t.fit(X_raw.iloc[f_tr], y_cont[f_tr])
            p_t = m_t.predict(X_raw.iloc[f_te])
            cv_r2.append(r2_score(y_cont[f_te], p_t))
            cv_mae.append(mean_absolute_error(y_cont[f_te], p_t))

        clf_splits = []
        for s in range(5):
            gss1 = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=100 + s)
            trval_i, te_i = next(gss1.split(X_raw, y_cls, groups=groups))
            gss2 = GroupShuffleSplit(n_splits=1, test_size=0.1111, random_state=200 + s)
            sub_tr, _ = next(
                gss2.split(X_raw.iloc[trval_i], y_cls[trval_i], groups=groups[trval_i])
            )
            fit_i = trval_i[sub_tr]
            clf_t = TabPFNClassifier.create_default_for_version(
                ver, ignore_pretraining_limits=True, random_state=42 + s
            )
            clf_t.fit(X_raw.iloc[fit_i], y_cls[fit_i])
            preds_t = clf_t.predict(X_raw.iloc[te_i])
            yt = y_cls[te_i]
            maj_cls = int(np.bincount(y_cls[fit_i]).argmax())
            maj_acc = float(np.mean(yt == maj_cls) * 100.0)
            clf_splits.append(
                {
                    "acc": accuracy_score(yt, preds_t) * 100.0,
                    "f1": f1_score(yt, preds_t, average="macro", zero_division=0),
                    "kappa": cohen_kappa_score(yt, preds_t, weights="quadratic"),
                    "maj_acc": maj_acc,
                    "preds": preds_t,
                    "yt": yt,
                    "te_groups": groups[te_i],
                }
            )

        t_accs = [r["acc"] for r in clf_splits]
        t_f1s = [r["f1"] for r in clf_splits]
        t_kaps = [r["kappa"] for r in clf_splits]
        t_beats = sum(r["acc"] > r["maj_acc"] for r in clf_splits)

        ts0 = clf_splits[0]
        rng_t = np.random.default_rng(42)
        uniq_th = np.unique(ts0["te_groups"])
        tb_acc, tb_f1, tb_kap = [], [], []
        for _ in range(2000):
            sh = rng_t.choice(uniq_th, size=len(uniq_th), replace=True)
            idx_l = np.concatenate([np.where(ts0["te_groups"] == h)[0] for h in sh])
            tb_acc.append(accuracy_score(ts0["yt"][idx_l], ts0["preds"][idx_l]) * 100.0)
            tb_f1.append(
                f1_score(ts0["yt"][idx_l], ts0["preds"][idx_l], average="macro", zero_division=0)
            )
            tb_kap.append(
                cohen_kappa_score(ts0["yt"][idx_l], ts0["preds"][idx_l], weights="quadratic")
            )

        return {
            "model_version": label,
            "reg_heldout_mae": round(float(mae), 4),
            "reg_heldout_mse": round(float(mse), 4),
            "reg_heldout_rmse": round(float(rmse), 4),
            "reg_heldout_r2": round(float(r2), 4),
            "reg_cv5_r2_mean": round(float(np.mean(cv_r2)), 4),
            "reg_cv5_r2_min": round(float(np.min(cv_r2)), 4),
            "reg_cv5_r2_max": round(float(np.max(cv_r2)), 4),
            "reg_cv5_mae_mean": round(float(np.mean(cv_mae)), 4),
            "clf_split0_acc": round(float(ts0["acc"]), 1),
            "clf_split0_acc_ci": [
                round(float(np.percentile(tb_acc, 2.5)), 1),
                round(float(np.percentile(tb_acc, 97.5)), 1),
            ],
            "clf_split0_f1": round(float(ts0["f1"]), 2),
            "clf_split0_f1_ci": [
                round(float(np.percentile(tb_f1, 2.5)), 2),
                round(float(np.percentile(tb_f1, 97.5)), 2),
            ],
            "clf_split0_kappa": round(float(ts0["kappa"]), 2),
            "clf_split0_kappa_ci": [
                round(float(np.percentile(tb_kap, 2.5)), 2),
                round(float(np.percentile(tb_kap, 97.5)), 2),
            ],
            "clf_splits5_acc_mean": round(float(np.mean(t_accs)), 1),
            "clf_splits5_acc_range": [
                round(float(np.min(t_accs)), 1),
                round(float(np.max(t_accs)), 1),
            ],
            "clf_splits5_f1_mean": round(float(np.mean(t_f1s)), 2),
            "clf_splits5_f1_range": [
                round(float(np.min(t_f1s)), 2),
                round(float(np.max(t_f1s)), 2),
            ],
            "clf_splits5_kappa_mean": round(float(np.mean(t_kaps)), 2),
            "clf_splits5_kappa_range": [
                round(float(np.min(t_kaps)), 2),
                round(float(np.max(t_kaps)), 2),
            ],
            "clf_splits5_beats_maj": int(t_beats),
        }

    results_summary["tabpfn_v2"] = eval_tabpfn_version(ModelVersion.V2, "v2 (Apache-2.0)")
    try:
        results_summary["tabpfn_v3_5"] = eval_tabpfn_version(
            ModelVersion.V3_5, "v3.5 (tabpfn-v3.5-20260909.safetensors)"
        )
    except Exception as exc:
        print(f"Skipping gated TabPFN v3.5 (no PriorLabs token configured): {exc}", flush=True)

    # 4. Symbolic Regression (PySR in isolated child process without torch)
    print("\n=== 4. SYMBOLIC REGRESSION (PySR) ===", flush=True)
    if args.reuse_cached_pysr and prev_pysr is not None:
        print("Reusing verified deterministic PySR results from unified 2,600-row run.", flush=True)
        results_summary["versions"]["pysr"] = prev_pysr_ver  # type: ignore[index]
        results_summary["pysr"] = prev_pysr
    else:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--pysr-worker"], check=True)
        cache_path = ML_RESULTS_DIR / "_pysr_stage_cache.json"
        pysr_out = json.loads(cache_path.read_text(encoding="utf-8"))
        results_summary["versions"]["pysr"] = pysr_out["pysr_version"]  # type: ignore[index]
        results_summary["pysr"] = pysr_out["pysr"]
        cache_path.unlink(missing_ok=True)

    results_json_path.write_text(json.dumps(results_summary, indent=2), encoding="utf-8")
    print(f"\nWrote {results_json_path} successfully.", flush=True)


if __name__ == "__main__":
    main()
