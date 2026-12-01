"""STEP 03~05: 전처리 조합 비교 실험, 변수 선택, 모델 학습·평가.

평가 프로토콜
  - 전체 891건을 Stratified 80:20으로 train(712) / test(179) 분할 (seed=42)
  - 모든 비교 실험은 train 내부 RepeatedStratifiedKFold(5-fold × 3회)로 평가 → 평균 ± 표준편차
  - test 세트는 '본 실험표(Base~Exp-3)'와 최종 모델 평가에만 사용 (실험 설계 단계에서 엿보지 않음)
"""
import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from xgboost import XGBClassifier

from config import CV_REPEATS, CV_SPLITS, DATA_PATH, FIG_DIR, SEED, TAB_DIR, TARGET, TEST_SIZE
from features import build_pipeline

warnings.filterwarnings("ignore")
import os
FORCE = os.environ.get("FORCE_RERUN") == "1"   # FORCE_RERUN=1 이면 캐시 무시하고 전부 재계산

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
METRIC_KO = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
             "f1": "F1", "roc_auc": "ROC-AUC"}
MODEL_ORDER = ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM"]
MODEL_COLORS = {"LogisticRegression": "#2a6f97", "RandomForest": "#61a961",
                "XGBoost": "#c8553d", "LightGBM": "#e0a030"}


def get_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=3000, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                                 random_state=SEED, n_jobs=2, eval_metric="logloss"),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                   random_state=SEED, n_jobs=2, verbose=-1),
    }


def load_split():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


CV = RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=SEED)


def cv_eval(pipe, X, y):
    r = cross_validate(pipe, X, y, cv=CV, scoring=METRICS, return_train_score=True, n_jobs=1)
    out = {}
    for m in METRICS:
        out[f"cv_{m}"] = r[f"test_{m}"].mean()
        out[f"cv_{m}_std"] = r[f"test_{m}"].std()
    out["train_accuracy"] = r["train_accuracy"].mean()
    out["train_roc_auc"] = r["train_roc_auc"].mean()
    out["gap_accuracy"] = out["train_accuracy"] - out["cv_accuracy"]
    out["gap_roc_auc"] = out["train_roc_auc"] - out["cv_roc_auc"]
    return out


def test_eval(pipe, X_tr, y_tr, X_te, y_te):
    p = clone(pipe).fit(X_tr, y_tr)
    pred = p.predict(X_te)
    proba = p.predict_proba(X_te)[:, 1]
    return {"test_accuracy": accuracy_score(y_te, pred), "test_precision": precision_score(y_te, pred),
            "test_recall": recall_score(y_te, pred), "test_f1": f1_score(y_te, pred),
            "test_roc_auc": roc_auc_score(y_te, proba)}, p


def run_grid(name, configs, X, y, models=None, with_test=None):
    """configs: {실험명: build_pipeline kwargs}. 결과 DataFrame 반환 + csv 저장."""
    path = TAB_DIR / f"{name}.csv"
    if path.exists() and not FORCE:          # 이미 계산된 결과 재사용 (재실행 시 시간 절약)
        print(f"[{name}] cached: {path.name}")
        return pd.read_csv(path, keep_default_na=False)
    models = models or get_models()
    rows = []
    for exp, kw in configs.items():
        for mname, model in models.items():
            t = time.time()
            pipe = build_pipeline(clone(model), **kw)
            res = {"experiment": exp, "model": mname, **cv_eval(pipe, X, y)}
            if with_test is not None:
                res.update(test_eval(pipe, X, y, *with_test)[0])
            res["n_features"] = n_features(pipe, X, y)
            rows.append(res)
            print(f"[{name}] {exp:<28} {mname:<18} cv_acc={res['cv_accuracy']:.4f} "
                  f"cv_auc={res['cv_roc_auc']:.4f} ({time.time()-t:.1f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TAB_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
    return df


def n_features(pipe, X, y):
    p = clone(pipe)
    p.steps[-1] = ("model", "passthrough")
    return p.fit(X, y).transform(X.iloc[:5]).shape[1]


# ---------------------------------------------------------------------------
# 실험 정의
# ---------------------------------------------------------------------------
def fs_curve(X, y):
    """RF Feature Importance 기반 상위 N개 선택 — N에 따른 성능 곡선."""
    if (TAB_DIR / "fs_curve.csv").exists() and not FORCE:
        return pd.read_csv(TAB_DIR / "fs_curve.csv")
    rows = []
    for enc, ks in [("onehot", [3, 5, 7, 10, 12, 15, 20, 28]), ("label", [3, 5, 7, 9, 11, 14])]:
        full = 28 if enc == "onehot" else 14
        for k in ks:
            kw = dict(impute="median", encode=enc, scale="standard")
            if k < full:
                kw.update(select="rf", k=k)
            for mname, model in get_models().items():
                r = cv_eval(build_pipeline(clone(model), **kw), X, y)
                rows.append({"encoding": enc, "k": k, "model": mname, **r})
                print(f"[fs_curve] {enc} k={k:<3} {mname:<18} auc={r['cv_roc_auc']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TAB_DIR / "fs_curve.csv", index=False, encoding="utf-8-sig")
    return df


def choose_k(curve):
    """모델 평균 CV ROC-AUC가 최대가 되는 N (동률 0.002 이내면 더 작은 N 선호)."""
    out = {}
    for enc, g in curve.groupby("encoding"):
        full = g["k"].max()
        m = g[g.k < full].groupby("k")["cv_roc_auc"].mean()
        best = m.max()
        out[enc] = int(m[m >= best - 0.002].index.min())
    return out


def main_configs(k):
    return {
        "Base": dict(base=True),
        "Exp-1": dict(impute="mean", encode="onehot", scale="standard"),
        "Exp-2": dict(impute="median", encode="label", scale="minmax", select="rf", k=k["label"]),
        "Exp-3": dict(impute="most_frequent", encode="onehot", scale="robust", select="rf", k=k["onehot"]),
    }


def ablation_configs(k):
    ref = dict(impute="median", encode="onehot", scale="standard")   # 기준(reference) 설정
    return {
        "impute": {
            "Mean": {**ref, "impute": "mean"},
            "Median": ref,
            "Most Frequent": {**ref, "impute": "most_frequent"},
            "Title별 Median": {**ref, "impute": "title_median", "age_by_title": True},
        },
        "encode": {
            "One-Hot": ref,
            "Label(Ordinal)": {**ref, "encode": "label"},
            "Target": {**ref, "encode": "target"},
        },
        "scale": {
            "None": {**ref, "scale": "none"},
            "Standard": ref,
            "MinMax": {**ref, "scale": "minmax"},
            "Robust": {**ref, "scale": "robust"},
        },
        "derived": {
            "Base(수치형 원본만)": dict(base=True),
            "원본 전체(파생 X)": {**ref, "derived": False},
            "원본 + 파생 변수": ref,
        },
        "select": {
            "선택 없음(28개)": ref,
            f"RF Importance (상위 {k['onehot']})": {**ref, "select": "rf", "k": k["onehot"]},
            f"SelectKBest-MI (상위 {k['onehot']})": {**ref, "select": "kbest", "k": k["onehot"]},
            f"RFE-LR (상위 {k['onehot']})": {**ref, "select": "rfe", "k": k["onehot"]},
        },
    }


# ---------------------------------------------------------------------------
# 시각화
# ---------------------------------------------------------------------------
def plot_fs_curve(curve, k):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, enc in zip(axes, ["onehot", "label"]):
        g = curve[curve.encoding == enc]
        for m in MODEL_ORDER:
            s = g[g.model == m].sort_values("k")
            ax.plot(s.k, s.cv_roc_auc, marker="o", label=m, color=MODEL_COLORS[m], lw=1.8)
        avg = g.groupby("k")["cv_roc_auc"].mean()
        ax.plot(avg.index, avg.values, ls="--", c="black", lw=1.2, label="4개 모델 평균")
        ax.axvline(k[enc], c="gray", ls=":", lw=1.2)
        ax.annotate(f"선택 N={k[enc]}", (k[enc], ax.get_ylim()[0] if False else avg.min()),
                    xytext=(5, -2), textcoords="offset points", fontsize=9, color="gray")
        full = g.k.max()
        ax.set_title(f"{'One-Hot' if enc=='onehot' else 'Label'} 인코딩 — RF 중요도 상위 N개 (전체 {full}개)")
        ax.set_xlabel("선택한 변수 수 N")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("CV ROC-AUC (5×3 fold 평균)")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_fs_curve.png")
    plt.close(fig)


def plot_ablation(abl, metric="cv_roc_auc"):
    titles = {"impute": "① 결측치 처리", "encode": "② 범주형 인코딩", "scale": "③ 스케일링",
              "derived": "④ 파생 변수", "select": "⑤ 변수 선택"}
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.6))
    for ax, (grp, df) in zip(axes, abl.items()):
        order = list(dict.fromkeys(df.experiment))
        sns.barplot(data=df, x="experiment", y=metric, hue="model", order=order, hue_order=MODEL_ORDER,
                    palette=MODEL_COLORS, ax=ax)
        lo = df[metric].min()
        ax.set_ylim(max(0.5, lo - 0.03), min(1.0, df[metric].max() + 0.015))
        ax.set_title(titles[grp])
        ax.set_xlabel("")
        ax.set_ylabel("CV ROC-AUC" if metric == "cv_roc_auc" else metric)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        for lab in ax.get_xticklabels():
            lab.set_ha("right")
        ax.legend_.remove()
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_ablation.png")
    plt.close(fig)


def plot_main(main):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric, lab in [(axes[0], "cv_accuracy", "CV Accuracy"), (axes[1], "cv_roc_auc", "CV ROC-AUC")]:
        sns.barplot(data=main, x="experiment", y=metric, hue="model", hue_order=MODEL_ORDER,
                    palette=MODEL_COLORS, ax=ax)
        ax.set_ylim(0.6, 0.92)
        ax.set_ylabel(lab)
        ax.set_xlabel("")
        ax.set_title(f"실험별 {lab} (train 5×3 CV)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "09_main_experiments.png")
    plt.close(fig)


def plot_overfit(sel_df):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    d = sel_df.copy()
    sns.barplot(data=d, x="model", y="gap_accuracy", hue="experiment", order=MODEL_ORDER, ax=ax,
                palette=["#9aa5b1", "#2a6f97", "#61a961", "#e0a030"])
    ax.set_ylabel("Train Acc − CV Acc (과적합 갭)")
    ax.set_xlabel("")
    ax.set_title("변수 선택 방법별 과적합 갭")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "10_overfit_gap.png")
    plt.close(fig)


def scale_study(X, y):
    """보충 실험: 스케일링 효과가 '모델 특성'(규제 강도, 거리 기반 여부)에 따라 어떻게 달라지는가."""
    from sklearn.neighbors import KNeighborsClassifier
    path = TAB_DIR / "scale_study.csv"
    if path.exists() and not FORCE:
        return pd.read_csv(path, keep_default_na=False)
    models = {"LR (C=1)": LogisticRegression(C=1, max_iter=5000),
              "LR (C=0.1)": LogisticRegression(C=0.1, max_iter=5000),
              "LR (C=0.01)": LogisticRegression(C=0.01, max_iter=5000),
              "KNN (k=15)": KNeighborsClassifier(n_neighbors=15)}
    rows = []
    for mname, m in models.items():
        for sc in ["none", "standard", "minmax", "robust"]:
            r = cv_eval(build_pipeline(clone(m), impute="median", encode="onehot", scale=sc), X, y)
            rows.append({"model": mname, "scaler": sc, "cv_accuracy": r["cv_accuracy"], "cv_roc_auc": r["cv_roc_auc"]})
            print(f"[scale_study] {mname:<12} {sc:<9} acc={r['cv_accuracy']:.4f} auc={r['cv_roc_auc']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


def run():
    X_tr, X_te, y_tr, y_te = load_split()
    print("train:", X_tr.shape, "test:", X_te.shape, "train 생존율:", round(y_tr.mean(), 4))

    curve = fs_curve(X_tr, y_tr)
    k = choose_k(curve)
    print("선택된 N:", k)
    plot_fs_curve(curve, k)

    main = run_grid("main_experiments", main_configs(k), X_tr, y_tr, with_test=(X_te, y_te))
    plot_main(main)

    abl = {}
    for grp, cfgs in ablation_configs(k).items():
        abl[grp] = run_grid(f"ablation_{grp}", cfgs, X_tr, y_tr)
    plot_ablation(abl)
    plot_overfit(abl["select"])
    scale_study(X_tr, y_tr)

    with open(TAB_DIR / "chosen_k.json", "w") as f:
        json.dump(k, f)
    return main, abl, k


if __name__ == "__main__":
    run()
