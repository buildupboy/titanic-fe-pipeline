"""가산점 항목: GridSearchCV 튜닝, 최종 test 평가, SHAP 설명, Feature Importance 시각화 고도화, AutoML 비교."""
import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from config import FIG_DIR, SEED, TAB_DIR
from experiments import MODEL_COLORS, MODEL_ORDER, get_models, load_split
from features import build_pipeline

warnings.filterwarnings("ignore")

K = json.load(open(TAB_DIR / "chosen_k.json"))
# 최종 전처리: 비교 실험에서 가장 안정적이었던 조합 (보고서 6장 참고)
FINAL_PREP = dict(impute="title_median", age_by_title=True, encode="onehot", scale="standard",
                  select="rf", k=K["onehot"])

GRIDS = {
    "LogisticRegression": {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
    "RandomForest": {"model__max_depth": [4, 6, 8, None], "model__min_samples_leaf": [1, 3],
                     "model__max_features": ["sqrt", 0.5]},
    "XGBoost": {"model__max_depth": [2, 3, 4], "model__learning_rate": [0.03, 0.1],
                "model__n_estimators": [200, 400]},
    "LightGBM": {"model__num_leaves": [4, 8, 15], "model__learning_rate": [0.03, 0.1],
                 "model__n_estimators": [200, 400]},
}


def test_metrics(y, pred, proba):
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred), "ROC-AUC": roc_auc_score(y, proba)}


def tune(X_tr, y_tr, X_te, y_te):
    import joblib, os
    cache = TAB_DIR / "tuned_models.joblib"
    if cache.exists() and os.environ.get("FORCE_RERUN") != "1":
        return pd.read_csv(TAB_DIR / "gridsearch_results.csv"), joblib.load(cache)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows, best = [], {}
    for name, model in get_models().items():
        t = time.time()
        pipe = build_pipeline(clone(model), **FINAL_PREP)
        default_cv = None
        gs = GridSearchCV(pipe, GRIDS[name], scoring="roc_auc", cv=cv, n_jobs=1, refit=True,
                          return_train_score=True)
        gs.fit(X_tr, y_tr)
        # 튜닝 전(기본 파라미터) 동일 fold 점수
        from sklearn.model_selection import cross_val_score
        default_cv = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc").mean()
        base_fit = clone(pipe).fit(X_tr, y_tr)
        m0 = test_metrics(y_te, base_fit.predict(X_te), base_fit.predict_proba(X_te)[:, 1])
        m1 = test_metrics(y_te, gs.predict(X_te), gs.predict_proba(X_te)[:, 1])
        best[name] = gs.best_estimator_
        rows.append({"model": name, "best_params": {k.replace("model__", ""): v for k, v in gs.best_params_.items()},
                     "cv_auc_default": default_cv, "cv_auc_tuned": gs.best_score_,
                     **{f"test_{k}_default": v for k, v in m0.items()},
                     **{f"test_{k}_tuned": v for k, v in m1.items()}})
        print(f"[grid] {name:<18} best={gs.best_params_} cv_auc {default_cv:.4f}->{gs.best_score_:.4f} "
              f"test_acc {m0['Accuracy']:.4f}->{m1['Accuracy']:.4f} ({time.time()-t:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TAB_DIR / "gridsearch_results.csv", index=False, encoding="utf-8-sig")
    joblib.dump(best, cache)
    return df, best


def plot_roc_cm(best, X_te, y_te, best_name):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for name in MODEL_ORDER:
        RocCurveDisplay.from_estimator(best[name], X_te, y_te, ax=axes[0], name=name,
                                       curve_kwargs={"color": MODEL_COLORS[name], "lw": 1.8})
    axes[0].plot([0, 1], [0, 1], ls="--", c="gray", lw=0.8)
    axes[0].set_title("튜닝 모델 ROC Curve (test)")
    axes[0].legend(fontsize=8, loc="lower right")
    ConfusionMatrixDisplay.from_estimator(best[best_name], X_te, y_te, display_labels=["사망", "생존"],
                                          cmap="Blues", ax=axes[1], colorbar=False)
    axes[1].set_title(f"Confusion Matrix — {best_name} (test)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "11_roc_confusion.png")
    plt.close(fig)


def original_var(feat: str) -> str:
    for p in ["Sex", "Embarked", "Title", "Deck"]:
        if feat.startswith(p + "_"):
            return p
    return feat


def explain(best, X_tr, y_tr, X_te, y_te, shap_model="XGBoost"):
    pipe = best[shap_model]
    pre = pipe[:-1]
    feats = list(pre.get_feature_names_out())      # 선택된 변수 이름
    Z_te = pd.DataFrame(pre.transform(X_te), columns=feats, index=X_te.index)
    model = pipe.named_steps["model"]

    explainer = shap.TreeExplainer(model)
    sv = explainer(Z_te)
    if sv.values.ndim == 3:          # RandomForest: 클래스별 값 → 생존(1) 클래스만
        sv = sv[:, :, 1]

    # (1) SHAP beeswarm
    plt.figure()
    shap.plots.beeswarm(sv, max_display=len(feats), show=False, plot_size=(8, 5))
    plt.title(f"SHAP Summary (beeswarm) — {shap_model}, test set", fontsize=11)
    plt.savefig(FIG_DIR / "12_shap_beeswarm.png")
    plt.close("all")

    # (2) SHAP dependence: Age, Fare/FarePerPerson
    dep = [f for f in ["Age", "FarePerPerson", "Pclass", "FamilySize"] if f in feats][:3]
    fig, axes = plt.subplots(1, len(dep), figsize=(4.2 * len(dep), 3.6))
    for ax, f in zip(np.atleast_1d(axes), dep):
        color_by = "Sex_female" if "Sex_female" in feats else None
        shap.plots.scatter(sv[:, f], color=sv[:, color_by] if color_by else None, ax=ax, show=False)
        ax.set_title(f"SHAP dependence — {f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "13_shap_dependence.png")
    plt.close("all")

    # (3) 세 가지 중요도 비교 (impurity / permutation / mean|SHAP|)
    imp_tree = pd.Series(model.feature_importances_, index=feats)
    perm = permutation_importance(pipe, X_te, y_te, n_repeats=30, random_state=SEED, scoring="roc_auc")
    # permutation은 '원본 컬럼' 단위 → 원변수 기준으로 비교
    perm_s = pd.Series(perm.importances_mean, index=X_te.columns)
    perm_sd = pd.Series(perm.importances_std, index=X_te.columns)
    shap_abs = pd.Series(np.abs(sv.values).mean(0), index=feats)

    imp = pd.DataFrame({"Gain(트리 내장)": imp_tree / imp_tree.sum(),
                        "mean|SHAP|": shap_abs / shap_abs.sum()}).sort_values("mean|SHAP|")
    imp.to_csv(TAB_DIR / "importance_feature_level.csv", encoding="utf-8-sig")

    # 원변수 단위 집계
    grp = pd.DataFrame({"mean|SHAP| (원변수 합)": shap_abs.groupby(shap_abs.index.map(original_var)).sum()})
    grp = grp / grp.sum()
    perm_pos = perm_s[perm_s.index.isin(["Name", "Sex", "Age", "Pclass", "Fare", "SibSp", "Parch",
                                          "Cabin", "Embarked", "Ticket"])]
    perm_tab = pd.DataFrame({"permutation ΔAUC": perm_pos, "std": perm_sd[perm_pos.index]}).sort_values("permutation ΔAUC")
    perm_tab.to_csv(TAB_DIR / "importance_permutation.csv", encoding="utf-8-sig")
    grp.to_csv(TAB_DIR / "importance_grouped_shap.csv", encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    ax = axes[0]
    y = np.arange(len(imp))
    ax.barh(y - 0.2, imp["Gain(트리 내장)"], height=0.4, color="#9aa5b1", label="Gain(트리 내장)")
    ax.barh(y + 0.2, imp["mean|SHAP|"], height=0.4, color="#c8553d", label="mean|SHAP|")
    ax.set_yticks(y, imp.index)
    ax.set_title(f"(a) 선택된 {len(feats)}개 변수 — 내장 중요도 vs SHAP (정규화)")
    ax.legend(fontsize=8, loc="lower right")
    ax = axes[1]
    g = grp.sort_values(grp.columns[0])
    ax.barh(g.index, g.iloc[:, 0], color="#2a6f97")
    ax.bar_label(ax.containers[0], fmt="%.2f", padding=2, fontsize=8)
    ax.set_title("(b) 원변수 단위 SHAP 중요도\n(One-Hot 더미·파생변수를 원 개념으로 합산)")
    ax = axes[2]
    ax.barh(perm_tab.index, perm_tab["permutation ΔAUC"], xerr=perm_tab["std"], color="#61a961",
            error_kw=dict(lw=0.8, capsize=2))
    ax.axvline(0, c="gray", lw=0.8)
    ax.set_title("(c) Permutation Importance (test, 30회)\n원본 컬럼을 섞었을 때 ROC-AUC 감소량")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "14_importance_comparison.png")
    plt.close(fig)

    # (4) 개별 예측 설명 (waterfall): 생존 확률 가장 높은/낮은 승객
    proba = pipe.predict_proba(X_te)[:, 1]
    fig = plt.figure()
    i_hi, i_lo = int(np.argmax(proba)), int(np.argmin(proba))
    for idx, tag in [(i_hi, "high"), (i_lo, "low")]:
        plt.figure()
        shap.plots.waterfall(sv[idx], max_display=10, show=False)
        p = X_te.iloc[idx]
        plt.title(f"{p['Name'][:38]} | {p['Sex']}, {p['Age']}세, {p['Pclass']}등석 → 예측 {proba[idx]:.2f}",
                  fontsize=9)
        plt.savefig(FIG_DIR / f"15_shap_waterfall_{tag}.png")
        plt.close("all")

    return {"features": feats, "shap_grouped": grp.iloc[:, 0].round(4).to_dict(),
            "perm": perm_tab["permutation ΔAUC"].round(4).to_dict(),
            "shap_top": (shap_abs / shap_abs.sum()).sort_values(ascending=False).round(4).to_dict(),
            "waterfall": {"high": [X_te.iloc[i_hi]["Name"], float(proba[i_hi])],
                          "low": [X_te.iloc[i_lo]["Name"], float(proba[i_lo])]}}


def automl(X_tr, y_tr, X_te, y_te, budget=90):
    from flaml import AutoML
    from features import build_preprocessor
    rows = []
    # (a) 원본 변수만 (특성 공학 없이) — 범주형은 category dtype으로 전달
    raw_cols = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    A_tr, A_te = X_tr[raw_cols].copy(), X_te[raw_cols].copy()
    for c in ["Sex", "Embarked"]:
        A_tr[c] = A_tr[c].astype("category")
        A_te[c] = pd.Categorical(A_te[c], categories=A_tr[c].cat.categories)
    # (b) 본 과제의 특성 공학 결과(파생 변수 포함, Label 인코딩) 입력
    pre = build_preprocessor(impute="title_median", age_by_title=True, encode="label", scale="none")
    pre.set_output(transform="pandas")
    B_tr = pre.fit_transform(X_tr, y_tr)
    B_te = pre.transform(X_te)
    for tag, (a, b) in {"FLAML (원본 변수)": (A_tr, A_te), "FLAML (+ 본 과제 특성 공학)": (B_tr, B_te)}.items():
        am = AutoML()
        am.fit(a, y_tr, task="classification", metric="roc_auc", time_budget=budget, seed=SEED,
               eval_method="cv", n_splits=5, verbose=0,
               estimator_list=["lgbm", "xgboost", "rf", "extra_tree", "lrl2"])
        pred, proba = am.predict(b), am.predict_proba(b)[:, 1]
        r = {"방법": tag, "best_estimator": am.best_estimator, "cv_roc_auc": 1 - am.best_loss,
             **test_metrics(y_te, pred, proba)}
        rows.append(r)
        print("[automl]", r, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TAB_DIR / "automl_results.csv", index=False, encoding="utf-8-sig")
    return df


def tuned_gap(best, X_tr, y_tr):
    """튜닝된 모델의 과적합 갭(Train Acc − CV Acc)."""
    from sklearn.model_selection import cross_validate
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for n, p in best.items():
        r = cross_validate(p, X_tr, y_tr, cv=cv, scoring="accuracy", return_train_score=True)
        rows.append({"model": n, "train_accuracy": r["train_score"].mean(), "cv_accuracy": r["test_score"].mean(),
                     "gap_accuracy": r["train_score"].mean() - r["test_score"].mean()})
    df = pd.DataFrame(rows)
    df.to_csv(TAB_DIR / "tuned_gap.csv", index=False, encoding="utf-8-sig")
    return df


def run():
    X_tr, X_te, y_tr, y_te = load_split()
    print("FINAL_PREP:", FINAL_PREP)
    grid, best = tune(X_tr, y_tr, X_te, y_te)
    best_name = grid.sort_values("cv_auc_tuned", ascending=False).iloc[0]["model"]
    print("CV 기준 최고 모델:", best_name)
    plot_roc_cm(best, X_te, y_te, best_name)
    tuned_gap(best, X_tr, y_tr)
    shap_model = best_name if best_name in ("XGBoost", "LightGBM", "RandomForest") else "XGBoost"
    ex = explain(best, X_tr, y_tr, X_te, y_te, shap_model=shap_model)
    ex["best_name"] = best_name
    ex["shap_model"] = shap_model
    with open(TAB_DIR / "explain_summary.json", "w", encoding="utf-8") as f:
        json.dump(ex, f, ensure_ascii=False, indent=2, default=str)
    automl(X_tr, y_tr, X_te, y_te)


if __name__ == "__main__":
    run()
