"""STEP 01~02: 데이터 준비 및 탐색적 데이터 분석(EDA)."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import DATA_PATH, FIG_DIR, TAB_DIR, TARGET

PALETTE = {0: "#9aa5b1", 1: "#2a6f97"}

COLUMN_DESC = [
    ("PassengerId", "식별자", "int", "승객 고유 번호 (모델 입력에서 제외)"),
    ("Survived", "타겟(이진)", "int", "생존 여부 (0 = 사망, 1 = 생존)"),
    ("Pclass", "순서형 범주", "int", "객실 등급 (1 = 1등석, 2 = 2등석, 3 = 3등석)"),
    ("Name", "텍스트", "str", "승객 이름 (호칭 Title 추출에 사용)"),
    ("Sex", "명목형 범주", "str", "성별 (male / female)"),
    ("Age", "수치형", "float", "나이 (결측 존재)"),
    ("SibSp", "수치형(이산)", "int", "함께 탑승한 형제자매·배우자 수"),
    ("Parch", "수치형(이산)", "int", "함께 탑승한 부모·자녀 수"),
    ("Ticket", "텍스트", "str", "티켓 번호 (동일 티켓 그룹 크기 계산에 사용)"),
    ("Fare", "수치형", "float", "운임 (티켓 단위 요금)"),
    ("Cabin", "텍스트", "str", "객실 번호 (결측 다수, Deck·HasCabin 추출에 사용)"),
    ("Embarked", "명목형 범주", "str", "탑승 항구 (C = Cherbourg, Q = Queenstown, S = Southampton)"),
]


def load():
    return pd.read_csv(DATA_PATH)


def iqr_outliers(s: pd.Series):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (s < lo) | (s > hi)
    return int(mask.sum()), lo, hi


def run():
    df = load()
    summary = {"shape": list(df.shape)}
    print("데이터 shape:", df.shape)
    print(df.head())
    print(df.dtypes)

    # ---- 컬럼 설명 표 ----
    desc = pd.DataFrame(COLUMN_DESC, columns=["컬럼", "유형", "dtype", "설명"])
    desc["결측 수"] = desc["컬럼"].map(df.isna().sum())
    desc["고유값 수"] = desc["컬럼"].map(df.nunique())
    desc.to_csv(TAB_DIR / "column_description.csv", index=False, encoding="utf-8-sig")

    # ---- 기술 통계 ----
    num_cols = ["Age", "SibSp", "Parch", "Fare"]
    df[num_cols].describe().T.round(2).to_csv(TAB_DIR / "numeric_describe.csv", encoding="utf-8-sig")

    # ---- 결측치 비율 ----
    miss = (df.isna().mean() * 100).sort_values(ascending=False)
    miss_tab = pd.DataFrame({"결측 수": df.isna().sum()[miss.index], "결측 비율(%)": miss.round(2)})
    miss_tab.to_csv(TAB_DIR / "missing_ratio.csv", encoding="utf-8-sig")
    summary["missing_pct"] = miss[miss > 0].round(2).to_dict()

    fig, ax = plt.subplots(figsize=(7, 3.2))
    m = miss[miss > 0]
    bars = ax.barh(m.index[::-1], m.values[::-1], color="#2a6f97")
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in m.values[::-1]], padding=3)
    ax.set_xlabel("결측 비율 (%)")
    ax.set_xlim(0, 100)
    ax.set_title("컬럼별 결측치 비율")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIG_DIR / "01_missing_ratio.png")
    plt.close(fig)

    # ---- 타겟 분포 ----
    vc = df[TARGET].value_counts().sort_index()
    summary["target_counts"] = {int(k): int(v) for k, v in vc.items()}
    summary["target_pos_rate"] = round(float(df[TARGET].mean()), 4)
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    sns.countplot(data=df, x=TARGET, hue=TARGET, palette=PALETTE, legend=False, ax=ax)
    for c in ax.containers:
        ax.bar_label(c, labels=[f"{int(v)} ({v/len(df)*100:.1f}%)" for v in c.datavalues], padding=2)
    ax.set_xticks([0, 1], ["사망 (0)", "생존 (1)"])
    ax.set_xlabel("")
    ax.set_ylabel("승객 수")
    ax.set_title("타겟(Survived) 분포")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIG_DIR / "02_target_distribution.png")
    plt.close(fig)

    # ---- Histogram ----
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, col in zip(axes.flat, ["Age", "Fare", "SibSp", "Parch"]):
        sns.histplot(data=df, x=col, hue=TARGET, multiple="stack", palette=PALETTE,
                     bins=30 if col in ("Age", "Fare") else range(0, int(df[col].max()) + 2),
                     ax=ax, edgecolor="white", linewidth=0.4)
        ax.set_title(f"{col} 분포 (생존 여부별 누적)")
        ax.spines[["top", "right"]].set_visible(False)
    ax = axes.flat[4]
    sns.histplot(np.log1p(df["Fare"]), bins=30, color="#2a6f97", ax=ax, edgecolor="white")
    ax.set_title("log(1+Fare) 분포 — 왜도 완화")
    ax.set_xlabel("log1p(Fare)")
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes.flat[5]
    sk = df[num_cols].skew().round(2)
    ax.bar(sk.index, sk.values, color=["#2a6f97" if v < 1 else "#c8553d" for v in sk.values])
    ax.bar_label(ax.containers[0], padding=2)
    ax.axhline(1, ls="--", c="gray", lw=0.8)
    ax.set_title("수치형 변수 왜도(Skewness)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_histograms.png")
    plt.close(fig)
    summary["skew"] = sk.to_dict()
    summary["skew_log_fare"] = round(float(np.log1p(df["Fare"]).skew()), 2)

    # ---- Boxplot + 이상치(IQR) ----
    out_rows = []
    for col in num_cols:
        n, lo, hi = iqr_outliers(df[col].dropna())
        out_rows.append({"변수": col, "하한(Q1-1.5IQR)": round(lo, 2), "상한(Q3+1.5IQR)": round(hi, 2),
                         "이상치 수": n, "이상치 비율(%)": round(n / df[col].notna().sum() * 100, 2),
                         "최댓값": df[col].max()})
    out_tab = pd.DataFrame(out_rows)
    out_tab.to_csv(TAB_DIR / "outliers_iqr.csv", index=False, encoding="utf-8-sig")
    summary["outliers"] = out_tab.set_index("변수")["이상치 수"].to_dict()
    summary["fare_zero"] = int((df["Fare"] == 0).sum())
    summary["fare_max"] = float(df["Fare"].max())

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    for ax, col in zip(axes, num_cols):
        sns.boxplot(data=df, x=TARGET, y=col, hue=TARGET, palette=PALETTE, legend=False, ax=ax,
                    flierprops=dict(marker="o", markersize=3, markerfacecolor="#c8553d", alpha=0.6))
        ax.set_xticks([0, 1], ["사망", "생존"])
        ax.set_xlabel("")
        ax.set_title(f"{col} (이상치 {summary['outliers'][col]}개)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_boxplots.png")
    plt.close(fig)

    # ---- 상관관계 Heatmap ----
    corr_df = df[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]].copy()
    corr_df["Sex_female"] = (df["Sex"] == "female").astype(int)
    corr_df["HasCabin"] = df["Cabin"].notna().astype(int)
    corr_df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    corr = corr_df.corr()
    corr.round(3).to_csv(TAB_DIR / "correlation.csv", encoding="utf-8-sig")
    summary["corr_with_target"] = corr["Survived"].drop("Survived").round(3).sort_values(key=abs, ascending=False).to_dict()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.75}, ax=ax)
    ax.set_title("상관관계 Heatmap (Pearson)")
    fig.savefig(FIG_DIR / "05_correlation_heatmap.png")
    plt.close(fig)

    # ---- Countplot / Barplot (범주형 vs 생존) ----
    eda = df.copy()
    eda["Title"] = eda["Name"].str.extract(r",\s*([^\.]+)\.")[0].str.strip()
    eda["Title"] = eda["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    eda.loc[~eda["Title"].isin(["Mr", "Mrs", "Miss", "Master"]), "Title"] = "Rare"
    eda["FamilySize"] = eda["SibSp"] + eda["Parch"] + 1

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, col in zip(axes[0], ["Sex", "Pclass", "Embarked"]):
        sns.countplot(data=eda, x=col, hue=TARGET, palette=PALETTE, ax=ax)
        ax.set_title(f"{col}별 생존/사망 인원")
        ax.legend(title="", labels=["사망", "생존"])
        ax.spines[["top", "right"]].set_visible(False)
    rates = {}
    for ax, col in zip(axes[1], ["Title", "FamilySize", "Pclass"]):
        if col == "Pclass":
            sns.barplot(data=eda, x="Pclass", y=TARGET, hue="Sex", palette=["#2a6f97", "#c8553d"],
                        errorbar=("ci", 95), ax=ax)
            ax.set_title("등급 × 성별 생존율 (95% CI)")
        else:
            order = ["Mr", "Mrs", "Miss", "Master", "Rare"] if col == "Title" else None
            sns.barplot(data=eda, x=col, y=TARGET, order=order, color="#2a6f97", errorbar=("ci", 95), ax=ax)
            ax.set_title(f"{col}별 생존율 (95% CI)")
            rates[col] = eda.groupby(col)[TARGET].mean().round(3).to_dict()
        ax.set_ylabel("생존율")
        ax.set_ylim(0, 1.05)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_categorical_survival.png")
    plt.close(fig)

    summary["rate_sex"] = df.groupby("Sex")[TARGET].mean().round(3).to_dict()
    summary["rate_pclass"] = {int(k): v for k, v in df.groupby("Pclass")[TARGET].mean().round(3).items()}
    summary["rate_embarked"] = df.groupby("Embarked")[TARGET].mean().round(3).to_dict()
    summary["rate_title"] = rates["Title"]
    summary["rate_family"] = {int(k): v for k, v in rates["FamilySize"].items()}
    summary["title_counts"] = eda["Title"].value_counts().to_dict()
    summary["rate_hascabin"] = {int(k): v for k, v in df.groupby(df["Cabin"].notna())[TARGET].mean().round(3).items()}
    summary["age_missing_survival"] = round(float(df.loc[df.Age.isna(), TARGET].mean()), 3)
    summary["age_present_survival"] = round(float(df.loc[df.Age.notna(), TARGET].mean()), 3)
    summary["age_median_by_title"] = eda.groupby("Title")["Age"].median().round(1).to_dict()

    with open(TAB_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
    return summary


if __name__ == "__main__":
    run()
