"""outputs/ 의 표·그림으로 제출용 PDF 보고서를 생성한다.  python report/build_report.py"""
import ast
import json
from pathlib import Path

import pandas as pd
from weasyprint import HTML

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
OUT = ROOT / "report"

# ▼ 제출 전 본인 정보로 수정
STUDENT = {
    "course": "[과제3] 특성 공학(Feature Engineering)<br>파이프라인 구현 및 성능 비교 실험",   # 표지 제목줄
    "dept": "컴퓨터공학과",
    "professor": "천세진 교수님",
    "sid": "2243453",
    "name": "우동균",
    "date": "2026/12/01",
    "github": "https://github.com/buildupboy/titanic-fe-pipeline",
}
ASSET = ROOT / "report" / "assets"

MODELS = ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM"]
SHORT = {"LogisticRegression": "LR", "RandomForest": "RF", "XGBoost": "XGB", "LightGBM": "LGBM"}


def rd(name, **kw):
    return pd.read_csv(TAB / name, keep_default_na=False, **kw)


eda = json.load(open(TAB / "eda_summary.json", encoding="utf-8"))
ex = json.load(open(TAB / "explain_summary.json", encoding="utf-8"))
K = json.load(open(TAB / "chosen_k.json"))
main = rd("main_experiments.csv")
abl = {g: rd(f"ablation_{g}.csv") for g in ["impute", "encode", "scale", "derived", "select"]}
grid = rd("gridsearch_results.csv")
gap = rd("tuned_gap.csv")
aml = rd("automl_results.csv")
scale_st = rd("scale_study.csv")
coldesc = rd("column_description.csv")
miss = pd.read_csv(TAB / "missing_ratio.csv", index_col=0)
outl = rd("outliers_iqr.csv")


def f3(x):
    return f"{x:.3f}"


def f4(x):
    return f"{x:.4f}"


def fig(name, cap, width="100%"):
    return (f'<figure><img src="{(FIG / name).as_uri()}" style="width:{width}">'
            f"<figcaption>{cap}</figcaption></figure>")


def table(df, fmt=None, best_cols=None, best="max", cls="", hl_rows=None):
    """DataFrame → HTML 표. best_cols 열은 최댓값(또는 최솟값)을 굵게."""
    fmt = fmt or {}
    best_cols = best_cols or []
    marks = {}
    for c in best_cols:
        v = pd.to_numeric(df[c], errors="coerce")
        marks[c] = v.max() if best == "max" else v.min()
    h = f'<table class="{cls}"><thead><tr>' + "".join(f"<th>{c}</th>" for c in df.columns) + "</tr></thead><tbody>"
    for i, (_, r) in enumerate(df.iterrows()):
        rc = ' class="hl"' if hl_rows and i in hl_rows else ""
        h += f"<tr{rc}>"
        for c in df.columns:
            v = r[c]
            s = fmt[c](v) if c in fmt and v != "" else str(v)
            if c in marks and v == marks[c]:
                s = f"<b>{s}</b>"
            h += f"<td>{s}</td>"
        h += "</tr>"
    return h + "</tbody></table>"


def pivot(df, value="cv_roc_auc"):
    p = df.pivot_table(index="experiment", columns="model", values=value, sort=False)[MODELS]
    p.columns = [SHORT[c] for c in p.columns]
    p["평균"] = p.mean(axis=1)
    return p.reset_index().rename(columns={"experiment": "설정"})


def avg(df, exp, col="cv_roc_auc"):
    return df[df.experiment == exp][col].mean()


def val(df, exp, model, col="cv_roc_auc"):
    return float(df[(df.experiment == exp) & (df.model == model)][col].iloc[0])


# ---------------------------------------------------------------- 수치 계산
m_avg = main.groupby("experiment")[["cv_accuracy", "cv_roc_auc", "test_accuracy", "test_roc_auc"]].mean()
d = abl["derived"]
auc_base, auc_raw, auc_fe = (avg(d, e) for e in ["Base(수치형 원본만)", "원본 전체(파생 X)", "원본 + 파생 변수"])
acc_base, acc_raw, acc_fe = (avg(d, e, "cv_accuracy") for e in ["Base(수치형 원본만)", "원본 전체(파생 X)", "원본 + 파생 변수"])
sel = abl["select"]
sel_names = list(dict.fromkeys(sel.experiment))
shap_g = ex["shap_grouped"]
derived_share = sum(shap_g.get(k, 0) for k in ["Title", "FarePerPerson", "Deck", "FamilySize", "HasCabin", "AgeGroup"])
best_main_cv = main.loc[main.cv_accuracy.idxmax()]
best_main_test = main.loc[main.test_accuracy.idxmax()]
knn = scale_st[scale_st.model == "KNN (k=15)"].set_index("scaler")["cv_roc_auc"]
lr001 = scale_st[scale_st.model == "LR (C=0.01)"].set_index("scaler")["cv_roc_auc"]

# ---------------------------------------------------------------- 표 구성
main_tab = main.copy()
main_tab["model"] = main_tab["model"].map(SHORT)
cfg = {"Base": ("없음*", "없음", "없음", "X"),
       "Exp-1": ("Mean", "One-Hot", "Standard", "X"),
       "Exp-2": ("Median", "Label", "MinMax", f"O (상위 {K['label']})"),
       "Exp-3": ("Most Frequent", "One-Hot", "Robust", f"O (상위 {K['onehot']})")}
cfg_tab = pd.DataFrame([(e, *v, int(main[main.experiment == e].n_features.iloc[0])) for e, v in cfg.items()],
                       columns=["실험", "결측치 처리", "인코딩", "스케일링", "Feature Selection", "입력 변수 수"])
mt = pd.DataFrame({
    "실험": main_tab.experiment, "모델": main_tab.model,
    "CV Acc": main_tab.cv_accuracy.map(f4), "± std": main_tab.cv_accuracy_std.map(f3),
    "CV Prec": main_tab.cv_precision.map(f4), "CV Rec": main_tab.cv_recall.map(f4),
    "CV F1": main_tab.cv_f1.map(f4), "CV AUC": main_tab.cv_roc_auc.map(f4),
    "Test Acc": main_tab.test_accuracy.map(f4), "Test Prec": main_tab.test_precision.map(f4),
    "Test Rec": main_tab.test_recall.map(f4), "Test F1": main_tab.test_f1.map(f4),
    "Test AUC": main_tab.test_roc_auc.map(f4)})
for c in ["CV Acc", "CV F1", "CV AUC", "Test Acc", "Test F1", "Test AUC"]:
    mx = mt[c].max()
    mt[c] = mt[c].map(lambda s, mx=mx: f"<b>{s}</b>" if s == mx else s)
mavg = m_avg.reset_index()
mavg.columns = ["실험", "CV Acc 평균", "CV AUC 평균", "Test Acc 평균", "Test AUC 평균"]

grid_tab = pd.DataFrame({
    "모델": grid.model.map(SHORT),
    "최적 하이퍼파라미터": grid.best_params.map(lambda s: ", ".join(f"{k}={v}" for k, v in ast.literal_eval(s).items())),
    "CV AUC 기본": grid.cv_auc_default.map(f4), "CV AUC 튜닝": grid.cv_auc_tuned.map(f4),
    "Test Acc 기본→튜닝": [f"{a:.4f} → {b:.4f}" for a, b in zip(grid["test_Accuracy_default"], grid["test_Accuracy_tuned"])],
    "Test AUC 기본→튜닝": [f"{a:.4f} → {b:.4f}" for a, b in zip(grid["test_ROC-AUC_default"], grid["test_ROC-AUC_tuned"])],
    "과적합 갭(튜닝 후)": gap.gap_accuracy.map(f3)})

sel_gap = sel.pivot_table(index="experiment", columns="model", values="gap_accuracy", sort=False)[MODELS]
sel_gap.columns = [SHORT[c] + " 갭" for c in sel_gap.columns]
sel_auc = pivot(sel)
sel_tab = sel_auc.merge(sel_gap.reset_index().rename(columns={"experiment": "설정"}), on="설정")

scale_tab = scale_st.pivot_table(index="model", columns="scaler", values="cv_roc_auc", sort=False)[["none", "standard", "minmax", "robust"]]
scale_tab.columns = ["None", "Standard", "MinMax", "Robust"]
scale_tab = scale_tab.reset_index().rename(columns={"model": "모델"})

aml_tab = pd.DataFrame({"방법": aml["방법"], "선택 모델": aml.best_estimator,
                        "내부 CV AUC": aml.cv_roc_auc.map(f4), "Test Acc": aml.Accuracy.map(f4),
                        "Test F1": aml.F1.map(f4), "Test AUC": aml["ROC-AUC"].map(f4)})
xgb_t = grid[grid.model == "XGBoost"].iloc[0]
lr_t = grid[grid.model == "LogisticRegression"].iloc[0]
aml_tab.loc[len(aml_tab)] = ["본 과제 파이프라인 + GridSearch (XGB)", "xgboost", f4(xgb_t.cv_auc_tuned),
                             f4(xgb_t["test_Accuracy_tuned"]), f4(xgb_t["test_F1_tuned"]), f4(xgb_t["test_ROC-AUC_tuned"])]
aml_tab.loc[len(aml_tab)] = ["본 과제 파이프라인 + GridSearch (LR)", "logistic", f4(lr_t.cv_auc_tuned),
                             f4(lr_t["test_Accuracy_tuned"]), f4(lr_t["test_F1_tuned"]), f4(lr_t["test_ROC-AUC_tuned"])]

col_tab = coldesc.copy()
miss_tab = miss[miss["결측 수"] > 0].reset_index().rename(columns={"index": "컬럼"})

ffmt = {c: f4 for c in ["LR", "RF", "XGB", "LGBM", "평균"]}
gfmt = {c: f3 for c in ["LR 갭", "RF 갭", "XGB 갭", "LGBM 갭"]}

# ---------------------------------------------------------------- HTML
CSS = """
@page { size: A4; margin: 17mm 16mm 18mm 16mm;
  @bottom-center { content: counter(page) " / " counter(pages); font-size: 8pt; color: #888; } }
@page :first { @bottom-center { content: none; } }
body { font-family: 'Noto Sans CJK KR', 'Noto Sans KR', sans-serif; font-size: 10pt; line-height: 1.6; color: #1d2733; }
h1 { font-size: 15pt; color: #12355b; border-bottom: 2px solid #12355b; padding-bottom: 3px; margin: 0 0 8px 0; page-break-after: avoid; }
h2 { font-size: 12pt; color: #12355b; margin: 14px 0 5px 0; page-break-after: avoid; }
h3 { font-size: 10.5pt; color: #2a6f97; margin: 10px 0 4px 0; page-break-after: avoid; }
p { margin: 4px 0 6px 0; text-align: justify; }
.section { page-break-before: always; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 8px 0; font-size: 8.4pt; page-break-inside: avoid; }
th { background: #12355b; color: white; padding: 3px 5px; font-weight: 600; text-align: center; }
td { border-bottom: 1px solid #d8dee6; padding: 2.5px 5px; text-align: center; }
tr:nth-child(even) td { background: #f4f7fa; }
tr.hl td { background: #fff4d6 !important; }
table.left td { text-align: left; }
table.small { font-size: 7.6pt; }
figure { margin: 6px 0 10px 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 8.4pt; color: #5a6878; margin-top: 2px; }
.box { background: #eef4fa; border-left: 4px solid #2a6f97; padding: 7px 11px; margin: 8px 0; page-break-inside: avoid; }
.warn { background: #fff7e6; border-left: 4px solid #e0a030; padding: 7px 11px; margin: 8px 0; page-break-inside: avoid; }
.box p, .warn p { margin: 2px 0; }
ul { margin: 3px 0 6px 0; padding-left: 18px; } li { margin: 1px 0; }
@page cover { margin: 20mm 30mm 15mm 30mm; @bottom-center { content: none; } }
.cover { page: cover; position: relative; height: 261mm; font-family: 'Noto Serif CJK KR', serif; color: #000; }
.cover .c-report { position: absolute; top: 20mm; left: 0; right: 0; text-align: center; font-size: 50pt; font-weight: 700; line-height: 1; letter-spacing: 0.22em; padding-left: 0.22em; }
.cover .c-title { position: absolute; top: 44mm; line-height: 1.45; left: 0; right: 0; text-align: center; font-size: 20pt; font-weight: 700; }
.cover .c-emblem { position: absolute; top: 76mm; left: 38mm; width: 74mm; }
.cover .c-info { position: absolute; top: 158mm; right: 0; width: 72mm; border: none; font-size: 15pt; font-weight: 700; margin: 0; }
.cover .c-info td { border: none; background: none !important; padding: 0; height: 11.6mm; }
.cover .c-info td.lab { width: 20mm; text-align: left; }
.cover .c-info td.val { text-align: right; }
.cover .c-info .sp { display: flex; justify-content: space-between; width: 15mm; }
.cover .c-info .sp i { font-style: normal; }
.cover .c-logo { position: absolute; top: 231mm; left: 43mm; width: 64mm; }
.toc { page-break-before: always; font-family: 'Noto Serif CJK KR', serif; }
.toc-title { text-align: center; font-size: 18pt; font-weight: 700; margin: 2mm 0 6mm 0; }
.toc-ch { font-size: 11.5pt; font-weight: 700; margin: 2.6mm 0 0.6mm 0; }
.toc-sec { font-size: 10pt; line-height: 1.5; margin: 0 0 0 7mm; }
.flow { display: flex; flex-wrap: wrap; align-items: center; justify-content: center; margin: 8px 0; font-size: 8.2pt; }
.flow div.n { border: 1.5px solid #2a6f97; border-radius: 5px; padding: 4px 6px; background: #f4f8fb; text-align: center; }
.flow div.a { padding: 0 4px; color: #2a6f97; font-weight: 700; }
code { font-family: 'Noto Sans Mono CJK KR', monospace; font-size: 8.6pt; background: #f0f2f5; padding: 0 3px; }
.two { display: flex; gap: 10px; } .two > div { flex: 1; }
.q { font-weight: 700; color: #12355b; margin-top: 8px; }
"""

H = []
LABELS = [("학  과", STUDENT["dept"]), ("교수님", STUDENT["professor"]), ("학  번", STUDENT["sid"]),
          ("이  름", STUDENT["name"]), ("제출일", STUDENT["date"])]
info_rows = "".join(
    f'<tr><td class="lab"><span class="sp">{"".join(f"<i>{c}</i>" for c in k.replace(" ", ""))}</span></td>'
    f'<td class="val">{v}</td></tr>' for k, v in LABELS)
H.append(f"""
<div class="cover">
  <div class="c-report">R E P O R T</div>
  <div class="c-title">{STUDENT['course']}</div>
  <img class="c-emblem" src="{(ASSET / 'donga_emblem.jpg').as_uri()}">
  <table class="c-info">{info_rows}</table>
  <img class="c-logo" src="{(ASSET / 'donga_logo.jpg').as_uri()}">
</div>
""")

# ---- 목차 (양식의 목차 페이지 형식)
TOC = [
    ("0. 요약", []),
    ("1. 데이터셋 소개 (STEP 01)", ["1.1 데이터 선택과 타겟 정의", "1.2 데이터 shape 및 컬럼 설명", "1.3 평가용 데이터 분할"]),
    ("2. 탐색적 데이터 분석 (STEP 02)", ["2.1 결측치 비율", "2.2 타겟 변수 분포 (불균형 여부)", "2.3 변수 분포 (Histogram)",
                                    "2.4 이상치 탐색 (Boxplot)", "2.5 상관관계 분석 (Heatmap)", "2.6 범주형 변수와 생존 (Countplot / Barplot)", "2.7 EDA 분석 결과 정리"]),
    ("3. Feature Engineering 과정 (STEP 03)", ["3.1 파이프라인 구조", "3.2 파생 변수 생성", "3.3 결측치 처리 비교",
                                              "3.4 범주형 인코딩 비교", "3.5 스케일링 비교"]),
    ("4. 변수 선택 (STEP 04)", ["4.1 Random Forest Feature Importance 기반 상위 N개 선정", "4.2 선택 방법 비교 및 제거 전/후 성능"]),
    ("5. 모델 학습 과정 (STEP 05)", ["5.1 모델과 기본 하이퍼파라미터", "5.2 평가 프로토콜", "5.3 GridSearchCV 하이퍼파라미터 튜닝"]),
    ("6. 성능 비교 표 (필수 실험 조합)", ["6.1 실험 설정", "6.2 성능 비교", "6.3 결과 해석"]),
    ("7. 설명 가능성 분석 · Feature Importance · AutoML", ["7.1 SHAP 분석", "7.2 Feature Importance 시각화 고도화", "7.3 AutoML 비교"]),
    ("8. 최종 결론 (Q1~Q5 · 한계)", []),
    ("부록. 재현 방법 및 코드 구조", []),
]
toc_html = "".join(f'<div class="toc-ch">{ch}</div>' + "".join(f'<div class="toc-sec">{x}</div>' for x in secs)
                   for ch, secs in TOC)
H.append(f'''<div class="toc"><div class="toc-title">목차</div>{toc_html}</div>''')

# ---- 요약
H.append(f"""
<div class="section">
<h1>0. 요약</h1>
<div class="box">
<p><b>데이터</b> Kaggle Titanic train.csv (891명 × 12컬럼, 수치형+범주형, 결측 포함) — 생존 여부(이진 분류)</p>
<p><b>방법</b> 모든 전처리를 sklearn <code>Pipeline</code>/<code>ColumnTransformer</code>로 구성해 교차검증 fold마다 다시 학습(누수 방지).
train 712명 내부의 5-fold×3회 반복 교차검증(15 fold)으로 모든 조합을 비교하고, test 179명은 최종 평가에만 사용.</p>
<p><b>핵심 결과</b></p>
<ul>
<li>특성 공학 전체 효과: Base(수치형 원본 5개) → 특성 공학 적용 시 4개 모델 평균 CV ROC-AUC <b>{auc_base:.3f} → {auc_fe:.3f}</b>
(+{auc_fe-auc_base:.3f}), CV Accuracy <b>{acc_base:.3f} → {acc_fe:.3f}</b> (+{(acc_fe-acc_base)*100:.1f}%p).
이 중 대부분은 범주형 변수(성별 등)를 인코딩해 쓰게 된 효과(+{auc_raw-auc_base:.3f})이고, 파생 변수가 추가로 +{auc_fe-auc_raw:.4f}를 더함.</li>
<li>파생 변수 Title(호칭)이 SHAP 기준 가장 중요한 변수(원변수 합산 {shap_g['Title']*100:.0f}%)이며, 파생 변수 전체가 SHAP 중요도의 <b>{derived_share*100:.0f}%</b>를 차지.</li>
<li>결측치 대체 방법(Mean/Median/Most Frequent/Title별 Median)과 스케일링 방법 차이는 트리 모델에서 ±0.005 이내로 fold 간 표준편차(약 0.03)보다 훨씬 작음 → <b>사실상 무의미</b>.</li>
<li>One-Hot은 선형 모델에서만 확실히 유리(LR AUC {val(abl['encode'],'One-Hot','LogisticRegression'):.3f} vs Label {val(abl['encode'],'Label(Ordinal)','LogisticRegression'):.3f}), 트리 모델은 Label·Target 인코딩과 동등하거나 Target이 더 좋음.</li>
<li>RF 중요도 상위 {K['onehot']}개 선택: 변수 28→{K['onehot']}개(57% 감소)로 줄여도 성능 유지, 과적합 갭은 소폭 감소. 과적합 감소에는 GridSearchCV의 규제 하이퍼파라미터가 훨씬 효과적(RF 갭 {val(sel,sel_names[0],'RandomForest','gap_accuracy'):.3f} → {float(gap[gap.model=='RandomForest'].gap_accuracy.iloc[0]):.3f}).</li>
<li>본 실험표 최고: CV 기준 <b>{best_main_cv.experiment} + {best_main_cv.model}</b> (CV Acc {best_main_cv.cv_accuracy:.4f}),
test 기준 <b>{best_main_test.experiment} + {best_main_test.model}</b> (Test Acc {best_main_test.test_accuracy:.4f}, AUC {best_main_test.test_roc_auc:.4f}).</li>
</ul>
<p><b>가산점 수행</b> Pipeline 객체 활용 · GridSearchCV · SHAP(beeswarm/dependence/waterfall) · Feature Importance 3종 비교 시각화 · AutoML(FLAML) 비교 · 평가지표 5종(Accuracy/Precision/Recall/F1/ROC-AUC)</p>
</div>

<h2>보고서 구성</h2>
<table class="left"><tr><th>장</th><th>내용</th><th>과제 단계</th></tr>
<tr><td>1. 데이터셋 소개</td><td>데이터 선택 이유, 컬럼 설명 표, shape, 평가용 분할</td><td>STEP 01</td></tr>
<tr><td>2. EDA</td><td>결측치·이상치·분포·상관관계·타겟 분포, 4종 필수 시각화, 분석 결과</td><td>STEP 02</td></tr>
<tr><td>3. Feature Engineering</td><td>파이프라인 구조, 파생 변수 7개, 결측/인코딩/스케일링 비교</td><td>STEP 03</td></tr>
<tr><td>4. 변수 선택</td><td>RF 중요도 상위 N 곡선, 4가지 방법 비교, 제거 전·후 성능 및 과적합</td><td>STEP 04</td></tr>
<tr><td>5. 모델 학습 과정</td><td>모델 4종, 평가 프로토콜, GridSearchCV</td><td>STEP 05</td></tr>
<tr><td>6. 성능 비교 표</td><td>Base / Exp-1 / Exp-2 / Exp-3 × 4개 모델 (CV + test, 지표 5종)</td><td>5. 실험 비교</td></tr>
<tr><td>7. 설명 가능성·AutoML</td><td>SHAP, 중요도 비교, FLAML 비교</td><td>가산점</td></tr>
<tr><td>8. 최종 결론</td><td>과제에서 요구한 5개 질문에 대한 답, 한계</td><td>결론</td></tr>
</table>
</div>
""")

# ---- 1. 데이터셋
H.append(f"""
<div class="section">
<h1>1. 데이터셋 소개 (STEP 01)</h1>
<h2>1.1 데이터 선택과 타겟 정의</h2>
<p>권장 데이터셋 중 <b>Titanic - Machine Learning from Disaster</b>(Kaggle)의 <code>train.csv</code>를 사용했다.
1912년 타이타닉호 승객 정보로 <b>생존 여부(Survived: 0 사망 / 1 생존)</b>를 예측하는 지도학습 이진 분류 문제이다.
결측치(Age, Cabin, Embarked), 수치형(Age, Fare, SibSp, Parch)과 범주형(Sex, Embarked, Pclass) 혼합, 텍스트(Name, Ticket, Cabin)에서
파생 변수를 뽑을 여지가 있어 특성 공학 실험에 적합하다. Kaggle의 test.csv는 정답이 없으므로 쓰지 않고, 정답이 있는 train.csv 891건만 사용했다.</p>
<table class="left"><tr><th>필수 조건</th><th>충족 여부</th></tr>
<tr><td>지도학습 데이터셋</td><td>O — 타겟 Survived (이진 분류)</td></tr>
<tr><td>수치형 + 범주형 변수 포함</td><td>O — 수치형 4개(Age, Fare, SibSp, Parch), 범주형 3개(Sex, Embarked, Pclass), 텍스트 3개</td></tr>
<tr><td>최소 500개 이상 샘플</td><td>O — 891개</td></tr></table>

<h2>1.2 데이터 shape 및 컬럼 설명</h2>
<p><code>df.shape</code> = <b>{tuple(eda['shape'])}</b> (행 891, 열 12). 모델 입력에서는 식별자 PassengerId를 제외하고, 텍스트 컬럼은 파생 변수 생성에만 사용한다.</p>
{table(col_tab, cls='left small')}

<h2>1.3 평가용 데이터 분할</h2>
<p>타겟 비율을 유지하는 Stratified 분할(seed=42)로 <b>train 712명 / test 179명</b>(8:2)으로 나눴다. 모든 비교 실험은 train 내부에서
<b>RepeatedStratifiedKFold(5-fold × 3회 = 15 fold)</b>로 평가해 평균과 표준편차를 보고하고, test는 본 실험표(6장)와 최종 모델 평가에만 사용했다.
test 179명은 1명이 0.56%p에 해당할 만큼 작아 우연 변동이 크므로, 설정 간 비교의 주 근거는 15-fold CV 평균으로 삼았다.</p>
</div>
""")

# ---- 2. EDA
r = eda
H.append(f"""
<div class="section">
<h1>2. 탐색적 데이터 분석 (STEP 02)</h1>
<h2>2.1 결측치 비율</h2>
<div class="two"><div>{table(miss_tab, fmt={'결측 비율(%)': lambda v: f'{v:.2f}'})}
<p>Cabin은 77%가 비어 있어 값 자체를 대체하기보다 <b>“기록 존재 여부(HasCabin)”와 “Deck(첫 글자, 결측=U)”</b>로 바꿔 쓰는 것이 합리적이다.
Age는 약 20% 결측으로 대체 전략 비교 대상이고, Embarked 2건은 최빈값으로 대체한다.
Age가 결측인 승객의 생존율은 {r['age_missing_survival']:.3f}로 기록이 있는 승객({r['age_present_survival']:.3f})보다 낮아, 결측이 무작위가 아닐 수 있음(MNAR 가능성)을 시사한다.</p></div>
<div>{fig('01_missing_ratio.png', '그림 1. 컬럼별 결측치 비율')}</div></div>

<h2>2.2 타겟 변수 분포 (불균형 여부)</h2>
<div class="two"><div>{fig('02_target_distribution.png', '그림 2. Survived 분포 (Countplot)', '75%')}</div>
<div><p>사망 {r['target_counts']['0']}명(61.6%), 생존 {r['target_counts']['1']}명(38.4%)으로 약 <b>1.6 : 1</b>이다.
극단적 불균형은 아니므로 오버/언더샘플링은 하지 않았고, 대신 (1) 분할·교차검증을 모두 Stratified로 하고
(2) Accuracy 외에 Precision/Recall/F1/ROC-AUC를 함께 보고했다. 모든 예측을 ‘사망’으로 해도 Accuracy 61.6%가 나오므로
이 값이 성능의 하한선(naive baseline)이다.</p></div></div>

<h2>2.3 변수 분포 (Histogram)</h2>
{fig('03_histograms.png', '그림 3. 수치형 변수 히스토그램(생존 여부별 누적)과 왜도')}
<ul>
<li><b>Fare</b>는 왜도 {r['skew']['Fare']}로 오른쪽 꼬리가 매우 긴 분포(최대 {r['fare_max']:.1f}, 0원 {r['fare_zero']}명). log1p 변환 시 왜도 {r['skew_log_fare']}로 완화된다.</li>
<li><b>SibSp·Parch</b>는 0에 몰린 이산 분포(왜도 {r['skew']['SibSp']}, {r['skew']['Parch']}). 개별로는 생존과 상관이 약해 합쳐서 FamilySize로 쓰는 편이 낫다.</li>
<li><b>Age</b>는 비교적 대칭(왜도 {r['skew']['Age']})이지만 10세 미만 아동 구간에서 생존 비율이 눈에 띄게 높다 → AgeGroup 파생의 근거.</li>
</ul>
</div>
""")

H.append(f"""
<div>
<h2>2.4 이상치 탐색 (Boxplot, IQR 규칙)</h2>
{fig('04_boxplots.png', '그림 4. 생존 여부별 Boxplot (빨간 점 = IQR 1.5배 밖의 값)')}
{table(outl, fmt={'하한(Q1-1.5IQR)': lambda v: f'{v:.2f}', '상한(Q3+1.5IQR)': lambda v: f'{v:.2f}', '최댓값': lambda v: f'{v:.2f}'})}
<p>IQR 기준 이상치는 Fare {r['outliers']['Fare']}개, Parch {r['outliers']['Parch']}개 등이지만 <b>대부분 오류가 아닌 실제 값</b>이다.
Fare 512는 1등석 스위트 실제 요금이고, Parch는 Q1=Q3=0이라 0이 아닌 모든 값이 이상치로 잡히는, IQR 규칙이 이산 변수에 맞지 않는 사례다.
따라서 이상치를 <b>삭제하지 않고</b>, (1) 영향을 줄이는 RobustScaler를 비교 실험에 넣고 (2) 트리 모델(이상치에 둔감)을 함께 비교했다.
Boxplot에서 생존자의 Fare 중앙값이 뚜렷이 높아 운임이 생존과 관련된 신호임을 확인할 수 있다.</p>

<h2>2.5 상관관계 분석 (Heatmap)</h2>
<div class="two"><div>{fig('05_correlation_heatmap.png', '그림 5. 상관관계 Heatmap (성별·HasCabin·FamilySize 포함)')}</div>
<div><p>Survived와의 상관계수(절댓값 순):</p>
<table><tr><th>변수</th><th>r</th></tr>
{''.join(f"<tr><td>{k}</td><td>{v:+.3f}</td></tr>" for k, v in r['corr_with_target'].items())}</table>
<p>성별(+0.54)이 압도적이고 Pclass(−0.34), HasCabin(+0.32), Fare(+0.26)가 뒤따른다. Pclass–Fare(−0.55), HasCabin–Pclass 간에도
강한 상관이 있어 ‘부유함’이라는 같은 정보를 여러 변수가 나눠 갖고 있다(다중공선성). FamilySize는 선형 상관이 0.02에 불과하지만
2.6절에서 보듯 <b>비선형(역U자) 관계</b>라 Pearson 상관만으로 변수를 버리면 안 된다.</p></div></div>
</div>
""")

H.append(f"""
<div>
<h2>2.6 범주형 변수와 생존 (Countplot / Barplot)</h2>
{fig('06_categorical_survival.png', '그림 6. 범주형 변수별 생존/사망 인원(위)과 생존율(아래, 95% 신뢰구간)')}
<ul>
<li><b>성별</b>: 여성 {r['rate_sex']['female']:.1%} vs 남성 {r['rate_sex']['male']:.1%} — 가장 강력한 신호(“여성과 아이 먼저”).</li>
<li><b>객실 등급</b>: 1등석 {r['rate_pclass']['1']:.1%} / 2등석 {r['rate_pclass']['2']:.1%} / 3등석 {r['rate_pclass']['3']:.1%}. 등급×성별을 보면 1·2등석 여성은 90% 이상 생존, 2·3등석 남성은 15% 내외.</li>
<li><b>탑승 항구</b>: C {r['rate_embarked']['C']:.1%}, Q {r['rate_embarked']['Q']:.1%}, S {r['rate_embarked']['S']:.1%} — C 항구에 1등석 승객이 많은 데서 오는 간접 효과로 보인다.</li>
<li><b>호칭(Title, 파생)</b>: Mr {r['rate_title']['Mr']:.1%}, Master(남자아이) {r['rate_title']['Master']:.1%}, Miss {r['rate_title']['Miss']:.1%}, Mrs {r['rate_title']['Mrs']:.1%}.
<b>같은 남성이어도 Master는 Mr보다 생존율이 3.7배</b> — 성별과 나이를 동시에 담은 강력한 파생 변수다.</li>
<li><b>가족 규모(FamilySize, 파생)</b>: 혼자 {r['rate_family']['1']:.1%}, 2~4명 {r['rate_family']['2']:.0%}~{r['rate_family']['4']:.0%}, 5명 이상 급락 — 역U자 관계.</li>
</ul>

<h2>2.7 EDA 분석 결과 정리</h2>
<table class="left">
<tr><th style="width:18%">항목</th><th>결과</th><th style="width:30%">→ 전처리 설계에 반영</th></tr>
<tr><td>데이터 품질 문제</td><td>Cabin 77% 결측, Age 19.9% 결측(결측 그룹 생존율이 낮음), Embarked 2건 결측. Fare 0원 {r['fare_zero']}건, 극단적 고액 운임 존재. 텍스트 컬럼(Name/Ticket/Cabin)은 그대로 쓸 수 없음.</td>
<td>Age 대체 전략 4종 비교, Cabin → HasCabin·Deck 변환, 이상치는 보존 + RobustScaler 비교</td></tr>
<tr><td>불균형 여부</td><td>생존 38.4% : 사망 61.6% (약 1.6:1), 경미한 불균형</td>
<td>Stratified 분할/CV, F1·ROC-AUC 병행 보고</td></tr>
<tr><td>주요 변수 특징</td><td>Sex·Pclass·Fare가 핵심. Name 속 호칭이 성별·나이·사회적 지위를 함께 담음. SibSp/Parch는 단독으로 약하지만 합치면 비선형 패턴. Fare는 강한 오른쪽 왜도, Pclass와 강한 상관.</td>
<td>Title, FamilySize, IsAlone, FarePerPerson, AgeGroup 파생</td></tr>
</table>
</div>
""")

# ---- 3. FE
H.append(f"""
<div class="section">
<h1>3. Feature Engineering 과정 (STEP 03)</h1>
<h2>3.1 파이프라인 구조</h2>
<div class="flow">
<div class="n">원본 DataFrame<br>(11컬럼)</div><div class="a">→</div>
<div class="n"><b>TitanicFeatureBuilder</b><br>파생 변수 생성<br>(Title별 Age 대체 옵션)</div><div class="a">→</div>
<div class="n"><b>ColumnTransformer</b><br>Age: 대체→AgeGroup→스케일<br>수치형: 대체→스케일<br>범주형: 최빈값→인코딩</div><div class="a">→</div>
<div class="n"><b>Feature Selection</b><br>SelectFromModel(RF)<br>상위 N개</div><div class="a">→</div>
<div class="n"><b>모델</b><br>LR / RF / XGB / LGBM</div>
</div>
<p>모든 단계를 하나의 sklearn <code>Pipeline</code> 객체로 묶었다(<code>src/features.py</code>의 <code>build_pipeline()</code>). 결측 대체값(평균·중앙값·Title별 중앙값),
스케일러 통계, 인코딩 사전, 변수 선택 기준이 <b>교차검증의 학습 fold에서만 학습</b>되므로 검증 fold 정보가 새지 않는다.
전처리를 전체 데이터에 먼저 적용하고 CV를 돌리면 성능이 낙관적으로 부풀려지는데, 이 구조로 그 문제를 막았다.
결측 대체·인코딩·스케일링·변수 선택 방법은 함수 인자로 바꿀 수 있어 모든 비교 실험이 같은 코드 경로를 탄다.</p>

<h2>3.2 파생 변수 생성 (필수, 7개)</h2>
<table class="left small">
<tr><th>파생 변수</th><th>생성 방법</th><th>근거 (EDA)</th></tr>
<tr><td><b>Title</b></td><td>Name에서 정규식 <code>,\\s*([^.]+)\\.</code>로 호칭 추출. Mlle/Ms→Miss, Mme→Mrs, 나머지 희귀 호칭(Dr, Rev, Col 등 23명)→Rare</td><td>Mr 15.7% vs Master 57.5% — 성별+나이+지위 정보</td></tr>
<tr><td><b>FamilySize</b></td><td>SibSp + Parch + 1</td><td>역U자 생존 패턴(2~4명 최고)</td></tr>
<tr><td><b>IsAlone</b></td><td>FamilySize == 1</td><td>단독 탑승객 생존율 30.4%</td></tr>
<tr><td><b>FarePerPerson</b></td><td>Fare / FamilySize (Fare는 티켓 단위 합산 요금이므로 1인당으로 환산)</td><td>가족 단위 요금 왜곡 보정</td></tr>
<tr><td><b>HasCabin</b></td><td>Cabin 기록 존재 여부 (0/1)</td><td>기록 有 66.7% vs 無 30.0% — 결측 자체가 정보</td></tr>
<tr><td><b>Deck</b></td><td>Cabin 첫 글자(A~G), 결측→U(Unknown), 1건뿐인 T→U</td><td>갑판 위치 = 구명정 접근성</td></tr>
<tr><td><b>AgeGroup</b></td><td>결측 대체 <u>후</u> Age를 0–12/12–18/18–35/35–60/60+ 5구간 순서형으로</td><td>아동 구간 생존율 높음, 비선형 관계</td></tr>
</table>
<p>AgeGroup은 대체가 끝난 Age로 만들어야 하므로 Age 전용 서브 파이프라인(대체 → <code>AgeGroupAdder</code> → 스케일러)에 넣었다.
파생 변수를 포함하면 입력은 One-Hot 기준 <b>28개</b>(수치 10 + Sex 2 + Embarked 3 + Title 5 + Deck 8), Label 기준 <b>14개</b>가 된다.</p>

<h3>파생 변수의 효과 (ablation, CV ROC-AUC)</h3>
{table(pivot(abl['derived']), fmt=ffmt, best_cols=['LR','RF','XGB','LGBM','평균'])}
<p>Base(수치형 원본 5개) → 범주형 포함 원본 전체 → +파생 변수 순으로 평균 AUC가 {auc_base:.3f} → {auc_raw:.3f} → <b>{auc_fe:.3f}</b>로 오른다.
파생 변수의 기여(+{auc_fe-auc_raw:.4f})는 범주형 변수 추가(+{auc_raw-auc_base:.3f})보다 작지만 4개 모델 모두에서 일관되게 양(+)이며,
특히 <b>Logistic Regression의 정확도를 {val(d,'원본 전체(파생 X)','LogisticRegression','cv_accuracy'):.4f} → {val(d,'원본 + 파생 변수','LogisticRegression','cv_accuracy'):.4f} (+{(val(d,'원본 + 파생 변수','LogisticRegression','cv_accuracy')-val(d,'원본 전체(파생 X)','LogisticRegression','cv_accuracy'))*100:.1f}%p)</b> 끌어올렸다.
선형 모델은 스스로 비선형·교호작용(나이×성별 등)을 만들지 못하므로, Title·FamilySize 같은 파생 변수가 그 역할을 대신해 준 것이다.
반면 XGBoost는 원본만으로도 트리 분할로 비슷한 패턴을 학습해 정확도 차이가 거의 없다.</p>
</div>
""")

H.append(f"""
<div>
<h2>3.3 결측치 처리 비교 (3-1)</h2>
<p>Age(와 수치형 전반)의 대체 방법 4가지를 비교했다. 다른 조건은 One-Hot + Standard + 파생 변수 사용 + 변수 선택 없음으로 고정.
범주형(Embarked)은 평균/중앙값이 정의되지 않으므로 모든 설정에서 최빈값으로 대체했다.</p>
{table(pivot(abl['impute']), fmt=ffmt, best_cols=['LR','RF','XGB','LGBM','평균'])}
<ul>
<li><b>Title별 Median</b>(본 과제에서 추가한 도메인 기반 대체): 학습 fold에서 호칭별 Age 중앙값(Master {r['age_median_by_title']['Master']}세, Miss {r['age_median_by_title']['Miss']}세, Mr {r['age_median_by_title']['Mr']}세, Mrs {r['age_median_by_title']['Mrs']}세)을 구해 채운다. 아이(Master)에게 성인 평균 29.7세를 넣는 왜곡을 없앤다.</li>
<li>결과: 4가지 방법의 평균 AUC 차이는 최대 {pivot(abl['impute'])['평균'].max()-pivot(abl['impute'])['평균'].min():.4f}로 <b>fold 간 표준편차(≈0.03)에 비해 무시할 수준</b>이다. Most Frequent가 근소하게 가장 낮은데, Age의 최빈값(24세)이 한쪽으로 치우친 값이기 때문이다.</li>
<li>대체 방법의 차이가 작은 이유: Title(Master/Mr/Miss…)이 이미 ‘나이대’ 정보를 대부분 갖고 있어, Age 결측을 어떻게 채우든 모델이 Title로 보완한다.</li>
<li><b>Drop NA</b>는 비교에서 제외했다. Age 결측 행을 지우면 학습 데이터의 19.9%가 사라지고, 결측 승객의 생존율이 다르므로(29.4% vs 40.6%) 표본이 편향되며, 무엇보다 <b>예측 시점에 Age가 없는 승객에게 예측을 할 수 없다</b>.</li>
</ul>

<h2>3.4 범주형 인코딩 비교 (3-2)</h2>
<p>Sex, Embarked, Title, Deck 4개 범주형 변수에 대해 One-Hot / Label(OrdinalEncoder) / Target 인코딩을 비교했다(Median + Standard 고정).
sklearn의 <code>LabelEncoder</code>는 타겟 전용이므로 특성에는 같은 역할의 <code>OrdinalEncoder</code>를 사용했다. Target 인코딩은 sklearn <code>TargetEncoder</code>로,
학습 데이터 내부에서 cross-fitting을 해 타겟 누수를 막는다.</p>
{table(pivot(abl['encode']), fmt=ffmt, best_cols=['LR','RF','XGB','LGBM','평균'])}
<ul>
<li><b>Logistic Regression</b>: Label 인코딩 시 AUC −{val(abl['encode'],'One-Hot','LogisticRegression')-val(abl['encode'],'Label(Ordinal)','LogisticRegression'):.4f}, 정확도 −{(val(abl['encode'],'One-Hot','LogisticRegression','cv_accuracy')-val(abl['encode'],'Label(Ordinal)','LogisticRegression','cv_accuracy'))*100:.1f}%p.
Title을 Mr=2, Mrs=3, Rare=4처럼 숫자로 바꾸면 선형 모델이 “Rare가 Mrs보다 1만큼 크다”는 존재하지 않는 순서를 학습하기 때문이다.</li>
<li><b>트리 모델</b>: Label과 One-Hot 차이가 작다(RF {val(abl['encode'],'One-Hot','RandomForest'):.4f} vs {val(abl['encode'],'Label(Ordinal)','RandomForest'):.4f}). 트리는 여러 번 분할해 임의 순서를 극복할 수 있다.</li>
<li><b>Target 인코딩</b>은 RandomForest에서 가장 좋았다(AUC {val(abl['encode'],'Target','RandomForest'):.4f}, 정확도 {val(abl['encode'],'Target','RandomForest','cv_accuracy'):.4f}). 범주를 생존율 하나의 숫자로 압축해
차원이 28→14로 줄고, RF의 과적합 갭도 {val(abl['encode'],'One-Hot','RandomForest','gap_accuracy'):.3f} → {val(abl['encode'],'Target','RandomForest','gap_accuracy'):.3f}로 크게 감소했다.</li>
</ul>

<h2>3.5 스케일링 비교 (3-3)</h2>
{table(pivot(abl['scale']), fmt=ffmt, best_cols=['LR','RF','XGB','LGBM','평균'])}
<p>4개 모델 모두 스케일러에 따른 AUC 차이가 0.003 이내다. <b>트리 모델은 값의 크기 순서만 보고 분할하므로 단조 변환인 스케일링에 이론적으로 불변</b>이며,
실제로 XGBoost는 네 설정 모두 {val(abl['scale'],'Standard','XGBoost'):.4f}로 동일했다. Logistic Regression도 차이가 작았는데, 원인을 확인하려고
<b>보충 실험</b>(규제 강도와 거리 기반 모델)을 추가했다.</p>
{table(scale_tab, fmt={c: f4 for c in ['None','Standard','MinMax','Robust']})}
<ul>
<li><b>LR</b>: 규제가 약한 C=1에서는 계수가 스케일 차이를 흡수해 거의 영향이 없지만, 규제를 강하게(C=0.01) 하면 None {lr001['none']:.4f} → Standard {lr001['standard']:.4f}로 차이가 커진다.
L2 규제는 모든 계수를 같은 크기로 벌하므로, 단위가 큰 변수(Fare 0~512)와 작은 변수(0/1)가 공정하게 벌받으려면 스케일을 맞춰야 한다.</li>
<li><b>KNN</b>(거리 기반): 스케일링 없이는 Fare가 거리를 지배해 AUC {knn['none']:.4f}에 그치지만 MinMax {knn['minmax']:.4f}로 <b>+{knn['minmax']-knn['none']:.3f}</b> 상승 — 스케일링이 결정적인 모델이다.</li>
<li>RobustScaler는 중앙값/IQR을 써서 Fare 이상치의 영향을 줄이지만, 본 데이터에서는 트리 모델이 주력이라 이점이 드러나지 않았다.</li>
</ul>
</div>
""")

# ---- 4. FS
sel_feats = ex["features"]
H.append(f"""
<div class="section">
<h1>4. 변수 선택 (STEP 04)</h1>
<h2>4.1 Random Forest Feature Importance 기반 상위 N개 선정</h2>
<p><code>SelectFromModel(RandomForestClassifier, max_features=N, threshold=-inf)</code>을 파이프라인 안에 넣어 <b>학습 fold마다</b> RF 불순도 중요도로 상위 N개를 고르게 했다.
N을 바꿔 가며 4개 모델의 CV AUC를 측정하고, <b>4개 모델 평균이 최고값과 0.002 이내인 가장 작은 N</b>을 선택했다(성능이 같다면 단순한 모델이 낫다는 원칙).</p>
{fig('07_fs_curve.png', f"그림 7. 선택 변수 수 N에 따른 CV ROC-AUC — One-Hot은 N={K['onehot']}, Label은 N={K['label']} 선택")}
<p>N=3에서는 성능이 크게 떨어지고(성별·호칭 정도만 남음), N≈10부터 평탄해진다. One-Hot 28개 중 <b>{K['onehot']}개</b>, Label 14개 중 <b>{K['label']}개</b>면
전체를 쓴 것과 같은 성능을 낸다. train 전체로 학습했을 때 선택된 {len(sel_feats)}개 변수는 다음과 같다(이 중 <b>6개가 파생 변수</b>).</p>
<div class="box"><p>{', '.join(f'<b>{f}</b>' if f in ['AgeGroup','FamilySize','FarePerPerson','HasCabin','Title_Mr','Deck_U'] else f for f in sel_feats)}</p></div>
<p>제거된 변수는 Embarked 더미 3개, Title_Mrs/Miss/Master/Rare, Deck A~G 등 표본이 적거나 다른 변수와 정보가 겹치는 더미들과 Parch, IsAlone(FamilySize와 중복)이다.
다만 Sex_male(Sex_female과 완전 중복)과 AgeGroup(Age와 중복)이 남아 있는데, <b>불순도 중요도는 변수 간 중복을 고려하지 않는다</b>는 한계를 보여 준다.</p>

<h2>4.2 선택 방법 비교 및 제거 전/후 성능 (필수)</h2>
<p>RF 중요도 외에 SelectKBest(상호정보량), RFE(Logistic Regression 기반)를 같은 N={K['onehot']}로 비교했다. ‘갭’ = Train Accuracy − CV Accuracy (과적합 정도).</p>
{table(sel_tab, fmt={**ffmt, **gfmt}, best_cols=['LR','RF','XGB','LGBM','평균'])}
{fig('10_overfit_gap.png', '그림 8. 변수 선택 방법별 과적합 갭 (작을수록 과적합이 적음)', '78%')}
<ul>
<li><b>RF Importance</b>: 변수 57%를 제거하고도 평균 AUC {sel_auc['평균'].iloc[0]:.4f} → {sel_auc['평균'].iloc[1]:.4f}로 사실상 동일. 과적합 갭은 4개 모델 모두 소폭(0.007~0.008) 줄었다.</li>
<li><b>SelectKBest(MI)</b>: XGBoost 정확도는 {val(sel,sel_names[2],'XGBoost','cv_accuracy'):.4f}로 가장 높았지만 RF·LGBM의 AUC는 하락. 갭 감소는 RF 중요도보다 크다.</li>
<li><b>RFE-LR</b>: 과적합 갭이 가장 크게 줄었으나(RF {val(sel,sel_names[0],'RandomForest','gap_accuracy'):.3f} → {val(sel,sel_names[3],'RandomForest','gap_accuracy'):.3f}) 트리 모델의 AUC도 0.014~0.017 하락.
LR 계수 기준이라 Fare·Age처럼 트리 모델이 잘게 쪼개 쓰는(=과적합의 재료이기도 한) 연속형 변수를 빼 버리기 때문이다. <b>갭 감소가 곧 성능 향상은 아니다.</b></li>
</ul>
</div>
""")

# ---- 5. 모델 학습
H.append(f"""
<div class="section">
<h1>5. 모델 학습 과정 (STEP 05)</h1>
<h2>5.1 모델과 기본 하이퍼파라미터</h2>
<table class="left"><tr><th>모델</th><th>설정 (비교 실험 공통)</th><th>특징</th></tr>
<tr><td>Logistic Regression</td><td>C=1.0, L2, max_iter=3000</td><td>선형 경계, 스케일·인코딩에 민감, 해석 용이</td></tr>
<tr><td>Random Forest</td><td>n_estimators=300, max_depth=None</td><td>배깅 앙상블, 깊은 트리 → 과적합 경향</td></tr>
<tr><td>XGBoost</td><td>n_estimators=300, learning_rate=0.05, max_depth=4</td><td>부스팅, 얕은 트리로 순차 보정</td></tr>
<tr><td>LightGBM</td><td>n_estimators=300, learning_rate=0.05, num_leaves=15</td><td>리프 단위 성장 부스팅, 빠름</td></tr>
</table>
<p>모든 모델은 random_state=42로 고정했다. 비교 실험에서는 하이퍼파라미터를 고정해 ‘전처리 차이’만 비교되도록 하고, 튜닝은 전처리 전략을 정한 뒤 마지막에 따로 했다.</p>

<h2>5.2 평가 프로토콜</h2>
<ul>
<li><b>비교 실험</b>: train 712명에서 RepeatedStratifiedKFold(5×3) → Accuracy/Precision/Recall/F1/ROC-AUC 평균·표준편차, Train 점수(과적합 갭)</li>
<li><b>본 실험표(6장)</b>: 위 CV 지표 + train 전체로 재학습 후 test 179명 지표</li>
<li><b>최종 모델</b>: 비교 실험 결과로 전처리를 확정 → GridSearchCV(5-fold, ROC-AUC 기준)로 튜닝 → test 평가</li>
</ul>

<h2>5.3 GridSearchCV 하이퍼파라미터 튜닝 (가산점)</h2>
<p>최종 전처리: <b>Title별 Median 대체 + One-Hot + Standard + RF 중요도 상위 {K['onehot']}개</b>.
대체 방법·스케일러는 성능 차이가 없어 해석이 자연스러운 쪽을, 인코딩은 4개 모델 평균이 가장 좋은 One-Hot을, 변수 선택은 같은 성능에 변수가 적은 쪽을 택했다.
전처리 + 변수 선택 + 모델 전체 Pipeline을 GridSearchCV에 넣어, 튜닝 중에도 누수가 없도록 했다.</p>
{table(grid_tab, cls='small')}
<ul>
<li>RandomForest는 <code>min_samples_leaf=3</code>(잎에 최소 3명)이 선택되며 CV AUC가 {grid.cv_auc_default[1]:.4f} → {grid.cv_auc_tuned[1]:.4f}로 가장 크게 개선됐고,
과적합 갭도 {val(sel,sel_names[1],'RandomForest','gap_accuracy'):.3f} → {float(gap[gap.model=='RandomForest'].gap_accuracy.iloc[0]):.3f}로 절반 이하가 됐다. LightGBM도 작은 <code>num_leaves=4</code>를 골랐다 — 891명 규모 데이터에는 단순한 트리가 맞다.</li>
<li>XGBoost의 기본 설정(lr 0.05, depth 4, 300그루)은 격자 밖이라 튜닝 결과(CV {grid.cv_auc_tuned[2]:.4f})가 기본({grid.cv_auc_default[2]:.4f})과 거의 같았다.</li>
<li><b>CV 개선이 test 개선으로 이어지지 않은 경우</b>(RF Test Acc {grid['test_Accuracy_default'][1]:.4f} → {grid['test_Accuracy_tuned'][1]:.4f})가 있다. test가 179명뿐이라 8명 차이가 4.5%p로 보이는 탓이 크고,
많은 조합 중 최고 CV 점수를 고르는 과정 자체가 CV 점수를 약간 낙관적으로 만든다(선택 편향). 그래서 결론은 CV 평균과 test를 함께 보고 내렸다.</li>
</ul>
{fig('11_roc_confusion.png', '그림 9. 튜닝 모델의 test ROC 곡선(왼쪽)과 CV 최고 모델 XGBoost의 혼동행렬(오른쪽)', '92%')}
</div>
""")

# ---- 6. 성능 비교
H.append(f"""
<div class="section">
<h1>6. 성능 비교 표 (필수 실험 조합)</h1>
<h2>6.1 실험 설정</h2>
{table(cfg_tab)}
<p style="font-size:8.4pt">* Base: 인코딩이 없으면 범주형을 쓸 수 없으므로 원본 수치형 5개(Pclass, Age, SibSp, Parch, Fare)만 사용. sklearn 모델은 NaN을 받지 못하므로
Age 결측만 통계값이 아닌 상수(−1)로 표시했다(통계적 대체 없음). Exp-1~3은 모두 파생 변수 7개를 포함하며, Exp-2/3의 변수 선택은 4장에서 정한 RF 중요도 상위 N개.</p>

<h2>6.2 성능 비교 (CV: train 5×3 fold 평균 / Test: 179명, 굵게 = 열 최고)</h2>
{table(mt, cls='small')}
<h3>실험별 4개 모델 평균</h3>
{table(mavg, fmt={c: f4 for c in mavg.columns[1:]}, best_cols=list(mavg.columns[1:]))}
{fig('09_main_experiments.png', '그림 10. 실험 조합별 CV Accuracy / ROC-AUC')}
</div>
<div>
<h2>6.3 결과 해석</h2>
<ul>
<li><b>Base 대비 Exp-1~3 모두 큰 폭 개선</b>: 평균 CV Accuracy {m_avg.loc['Base','cv_accuracy']:.4f} → {m_avg.drop('Base')['cv_accuracy'].min():.4f}~{m_avg.drop('Base')['cv_accuracy'].max():.4f}, test Accuracy {m_avg.loc['Base','test_accuracy']:.4f} → 0.80 이상.
Base의 test 정확도({m_avg.loc['Base','test_accuracy']:.3f})는 ‘모두 사망’ 예측(61.5%)과 비슷한 수준으로, 성별·호칭 없이는 거의 예측하지 못한다.
Base의 RF는 train 정확도가 CV보다 {val(main,'Base','RandomForest','gap_accuracy'):.3f} 높아 정보가 부족한 변수로 노이즈를 외우고 있었다.</li>
<li><b>Exp-1 vs Exp-3</b>(둘 다 One-Hot): 평균 AUC는 Exp-1({m_avg.loc['Exp-1','cv_roc_auc']:.4f})이, 평균 정확도는 Exp-3({m_avg.loc['Exp-3','cv_accuracy']:.4f})이 근소하게 높다.
3장 ablation에 따르면 Mean↔Most Frequent, Standard↔Robust 차이는 거의 없으므로, 두 실험의 차이는 주로 <b>변수 선택(28→{K['onehot']}개)</b>에서 온다.
변수 선택은 트리 모델의 정확도를 높이고(XGB {val(main,'Exp-1','XGBoost','cv_accuracy'):.4f}→{val(main,'Exp-3','XGBoost','cv_accuracy'):.4f}) LR의 정확도는 낮췄다({val(main,'Exp-1','LogisticRegression','cv_accuracy'):.4f}→{val(main,'Exp-3','LogisticRegression','cv_accuracy'):.4f}).</li>
<li><b>Exp-2(Label + 상위 {K['label']}개)</b>는 트리 모델에서는 Exp-1과 대등하지만 LR이 크게 떨어져({val(main,'Exp-2','LogisticRegression','cv_accuracy'):.4f}) 평균이 가장 낮다 — Label 인코딩은 선형 모델과 맞지 않는다.</li>
<li>CV 최고 정확도는 <b>Exp-3 + XGBoost({val(main,'Exp-3','XGBoost','cv_accuracy'):.4f})</b>, test 최고는 <b>Exp-1 + LR(Acc {val(main,'Exp-1','LogisticRegression','test_accuracy'):.4f}, AUC {val(main,'Exp-1','LogisticRegression','test_roc_auc'):.4f})</b>로 서로 다르다.
fold 간 표준편차가 0.03 안팎이므로 Exp-1/Exp-3 내 모델 간 1%p 안팎의 차이는 통계적으로 구분하기 어렵다. 명확히 말할 수 있는 것은
<b>“Base ≪ 특성 공학 적용”</b>, <b>“선형 모델에는 One-Hot”</b> 두 가지다.</li>
<li>Recall이 Precision보다 대체로 낮다(생존자를 사망으로 놓치는 경우가 더 많음). 생존자 탐지가 중요하다면 결정 임계값을 0.5보다 낮추는 조정이 가능하다.</li>
</ul>
</div>
""")

# ---- 7. 설명 가능성
H.append(f"""
<div class="section">
<h1>7. 설명 가능성 분석 · Feature Importance · AutoML (가산점)</h1>
<h2>7.1 SHAP 분석 (튜닝된 XGBoost, test set)</h2>
<div class="two"><div>{fig('12_shap_beeswarm.png', '그림 11. SHAP beeswarm — 점 하나가 승객 한 명, 오른쪽일수록 생존 쪽으로 기여')}</div>
<div><ul>
<li><b>Title_Mr</b>가 1위: Mr이면(빨강) 생존 확률을 크게 낮추고, 아니면 높인다. 성별(Sex_female)보다 영향이 크다 — 성인 남성이라는 정보까지 담았기 때문.</li>
<li><b>FarePerPerson</b>(파생)이 원본 Fare보다 상위: 1인당 요금이 높을수록 생존 쪽.</li>
<li><b>Age</b>: 어릴수록(파랑) 생존 쪽, 고령일수록 사망 쪽.</li>
<li><b>Pclass</b>: 3등석(빨강)이면 일관되게 음(−)의 기여.</li>
<li><b>Deck_U</b>(객실 기록 없음): 사망 쪽 — 결측을 정보로 바꾼 파생 변수가 실제로 쓰였다.</li>
<li><b>Sex_male, AgeGroup</b>은 기여 0: 각각 Sex_female, Age와 정보가 완전히 겹쳐 모델이 쓰지 않았다(4.1절의 중복 문제를 SHAP이 확인).</li>
</ul></div></div>
{fig('13_shap_dependence.png', '그림 12. SHAP dependence plot (x축은 표준화된 값, 색 = 여성 여부). Pclass는 등급과 성별의 교호작용이 뚜렷하다.')}
<div class="two"><div>{fig('15_shap_waterfall_high.png', f"그림 13. 생존 확률 최고 승객 ({ex['waterfall']['high'][1]:.3f})")}</div>
<div>{fig('15_shap_waterfall_low.png', f"그림 14. 생존 확률 최저 승객 ({ex['waterfall']['low'][1]:.3f})")}</div></div>
<p>개별 설명(waterfall): 생존 확률이 가장 높은 승객은 1등석 여성(백작부인)으로 Mr 아님·여성·1등석·높은 요금이 모두 생존 쪽으로 더해졌고,
가장 낮은 승객은 3등석 성인 남성(Mr)으로 반대 방향의 기여가 누적됐다. 모델의 판단 근거가 EDA에서 본 역사적 사실(“여성과 아이 먼저”, 등급 차이)과 일치한다.</p>
</div>

<div>
<h2>7.2 Feature Importance 시각화 고도화 — 세 가지 중요도 비교</h2>
{fig('14_importance_comparison.png', '그림 15. (a) XGBoost 내장 Gain 중요도 vs mean|SHAP| (b) One-Hot 더미를 원래 개념으로 합산한 SHAP 중요도 (c) 원본 컬럼 단위 Permutation Importance')}
<ul>
<li><b>(a) 내장 중요도의 편향</b>: Gain은 Title_Mr에 55%를 몰아주지만 SHAP은 24%로 평가한다. Gain은 ‘처음 크게 나누는 변수’에 점수를 몰아주는 경향이 있어,
실제 예측 기여를 보려면 SHAP이 더 공정하다. Pclass도 Gain(0.18) > SHAP(0.10)으로 과대평가된다.</li>
<li><b>(b) 원변수 단위 집계</b>: Title {shap_g['Title']:.2f}, Sex {shap_g['Sex']:.2f}, FarePerPerson {shap_g['FarePerPerson']:.2f}, Age {shap_g['Age']:.2f} 순.
파생 변수(Title·FarePerPerson·Deck·FamilySize·HasCabin·AgeGroup)의 합이 <b>{derived_share:.2f}</b>로 전체 설명력의 절반을 넘는다.</li>
<li><b>(c) Permutation Importance</b>(원본 컬럼을 무작위로 섞었을 때 test AUC 감소, 30회 반복): <b>Name</b>이 {ex['perm']['Name']:.3f}로 1위다.
Name 자체는 모델에 들어가지 않지만, Name을 섞으면 거기서 뽑은 Title이 무너지기 때문이다 — <b>텍스트 컬럼에서 뽑은 파생 변수의 가치를 원본 컬럼 수준에서 확인</b>한 결과다.
Ticket·Embarked는 0으로, 최종 파이프라인이 실제로 쓰지 않음(변수 선택에서 제외)을 보여 준다.</li>
</ul>

<h2>7.3 AutoML 비교 (FLAML, 각 90초)</h2>
<p>같은 train/test 분할에서 FLAML AutoML(후보: LightGBM, XGBoost, RF, ExtraTrees, LR)에 (a) 원본 변수 7개만 넣은 경우와 (b) 본 과제의 특성 공학 결과를 넣은 경우를 비교했다.</p>
{table(aml_tab)}
<ul>
<li>AutoML의 <b>내부 CV AUC</b>는 원본 변수 입력 시 {aml.cv_roc_auc[0]:.4f}로 가장 높게 나오지만 test AUC는 {aml['ROC-AUC'][0]:.4f}로 가장 낮다.
수십~수백 개 설정을 같은 CV로 평가해 최고를 고르므로 내부 점수가 낙관적으로 부풀려진다(선택 편향).</li>
<li>같은 AutoML이라도 <b>특성 공학 결과를 입력하면 test Acc {aml.Accuracy[0]:.4f} → {aml.Accuracy[1]:.4f}, AUC {aml['ROC-AUC'][0]:.4f} → {aml['ROC-AUC'][1]:.4f}</b>로 개선된다.
AutoML은 모델·하이퍼파라미터 탐색은 대신해 주지만 이름에서 호칭을 뽑는 것 같은 <b>도메인 기반 특성 생성은 대신하지 못한다</b>.</li>
<li>수작업 파이프라인 + GridSearch는 AutoML(특성 공학 입력)과 비슷한 수준으로, 이 데이터 규모에서는 모델 탐색보다 특성 설계가 성능을 좌우한다.</li>
</ul>
</div>
""")

# ---- 8. 결론
e = abl["encode"]
H.append(f"""
<div class="section">
<h1>8. 최종 결론</h1>
<p class="q">Q1. 어떤 전처리 전략이 가장 효과적이었는가?</p>
<p><b>범주형 변수를 인코딩해 활용하고 도메인 지식으로 파생 변수를 만드는 것</b>이 압도적으로 효과적이었다(평균 CV AUC {auc_base:.3f} → {auc_fe:.3f}).
반면 결측치 대체 방법(4종)과 스케일러(4종) 선택은 트리 모델에서 차이가 0.005 이내로, fold 간 변동(≈0.03)보다 훨씬 작아 성능을 좌우하지 않았다.
최종 권장 조합은 <b>Title별 Median 대체 + One-Hot + StandardScaler + RF 중요도 상위 {K['onehot']}개 + (튜닝된) XGBoost/LightGBM</b>이며,
해석이 중요하면 같은 전처리의 Logistic Regression도 test AUC {lr_t['test_ROC-AUC_tuned']:.3f}로 충분히 경쟁력 있다.</p>

<p class="q">Q2. One-Hot Encoding이 항상 좋은가?</p>
<p><b>아니다. 모델에 따라 다르다.</b> 선형 모델(LR)에서는 One-Hot이 Label보다 AUC {val(e,'One-Hot','LogisticRegression')-val(e,'Label(Ordinal)','LogisticRegression'):.3f}, 정확도 {(val(e,'One-Hot','LogisticRegression','cv_accuracy')-val(e,'Label(Ordinal)','LogisticRegression','cv_accuracy'))*100:.1f}%p 높아 필수적이다(가짜 순서 문제).
그러나 트리 모델에서는 Label과 거의 같고, RandomForest에서는 <b>Target 인코딩이 가장 좋았다</b>(AUC {val(e,'Target','RandomForest'):.4f}). One-Hot은 차원을 14→28로 두 배로 늘리고,
Deck처럼 표본이 적은 범주의 더미(Deck_G 등)는 변수 선택에서 대부분 탈락했다. 범주 수가 많거나 트리 모델을 쓴다면 Label/Target 인코딩이 더 효율적이다.</p>

<p class="q">Q3. Feature Selection이 과적합 감소에 기여했는가?</p>
<p><b>소폭 기여했지만, 주된 수단은 아니었다.</b> RF 중요도 상위 {K['onehot']}개 선택은 변수를 57% 줄이면서 성능을 유지했고 4개 모델 모두에서 과적합 갭을 0.007~0.008 줄였다.
RFE는 갭을 크게 줄였지만(RF {val(sel,sel_names[0],'RandomForest','gap_accuracy'):.3f}→{val(sel,sel_names[3],'RandomForest','gap_accuracy'):.3f}) 유용한 연속형 변수까지 제거해 AUC가 떨어졌다.
과적합을 가장 크게 줄인 것은 GridSearchCV가 고른 <b>모델 복잡도 규제</b>(RF min_samples_leaf=3 → 갭 {float(gap[gap.model=='RandomForest'].gap_accuracy.iloc[0]):.3f}, LGBM num_leaves=4 → {float(gap[gap.model=='LightGBM'].gap_accuracy.iloc[0]):.3f})였다.
변수 선택의 실질적 이점은 과적합 감소보다 <b>같은 성능을 더 적은 변수로 내는 단순성·해석 용이성</b>에 있었다.</p>

<p class="q">Q4. 스케일링이 모델별로 어떤 영향을 미쳤는가?</p>
<p><b>트리 계열(RF·XGB·LGBM)에는 영향이 없다</b>(XGBoost는 4개 스케일러 모두 AUC {val(abl['scale'],'Standard','XGBoost'):.4f}로 동일) — 분할은 값의 순서만 보기 때문이다.
<b>LR은 규제 강도에 따라 다르다</b>: C=1에서는 차이가 0.002 이내였지만 C=0.01에서는 Standard가 None보다 {lr001['standard']-lr001['none']:.3f} 높았다.
<b>거리 기반 KNN은 결정적</b>이다(None {knn['none']:.3f} → MinMax {knn['minmax']:.3f}). 즉 스케일링은 “항상 하는 전처리”라기보다 모델이 값의 크기를 직접 쓰는지에 따라 필요성이 갈린다.</p>

<p class="q">Q5. Feature Engineering이 실제 성능 향상에 얼마나 기여했는가?</p>
<ul>
<li>Base → 특성 공학 적용: 평균 CV Accuracy <b>+{(acc_fe-acc_base)*100:.1f}%p</b>, AUC <b>+{auc_fe-auc_base:.3f}</b>, test 평균 Accuracy {m_avg.loc['Base','test_accuracy']:.3f} → {m_avg.loc['Exp-1','test_accuracy']:.3f}.</li>
<li>그중 파생 변수만의 순수 기여: 평균 AUC +{auc_fe-auc_raw:.4f}, LR 정확도 +{(val(d,'원본 + 파생 변수','LogisticRegression','cv_accuracy')-val(d,'원본 전체(파생 X)','LogisticRegression','cv_accuracy'))*100:.1f}%p, RF +{(val(d,'원본 + 파생 변수','RandomForest','cv_accuracy')-val(d,'원본 전체(파생 X)','RandomForest','cv_accuracy'))*100:.1f}%p. 표현력이 약한 모델일수록 효과가 크다.</li>
<li>모델 내부 기여: SHAP 중요도의 {derived_share*100:.0f}%가 파생 변수에서 나오고, 변수 선택에서 살아남은 {K['onehot']}개 중 6개가 파생 변수다.</li>
<li>AutoML에 같은 파생 변수를 넣으면 test AUC가 {aml['ROC-AUC'][1]-aml['ROC-AUC'][0]:+.3f} 개선 — 특성 공학의 효과는 모델 선택과 독립적이다.</li>
</ul>

<h2>한계 및 개선 방향</h2>
<ul>
<li>데이터가 891명으로 작아 설정 간 차이 대부분이 통계적 오차 범위 안에 있다. 반복 CV를 썼지만 test(179명) 결과는 변동이 크다.</li>
<li>FarePerPerson을 FamilySize로 나눴지만 실제로 같은 티켓을 쓴 그룹 크기(친구·하인 포함)로 나누면 더 정확하다. 이 경우 test 승객의 티켓 정보를 어떻게 다룰지(누수 문제) 설계가 필요하다.</li>
<li>Title_Mr와 Sex, Age와 AgeGroup처럼 중복 변수가 남는다. 상관 기반 중복 제거나 SHAP 기반 선택을 추가하면 더 간결한 모델을 만들 수 있다.</li>
<li>분류 임계값(0.5) 조정, 모델 앙상블(stacking)은 다루지 않았다.</li>
</ul>
</div>

<div class="section">
<h1>부록. 재현 방법 및 코드 구조</h1>
<p>소스코드: <b>{STUDENT['github']}</b></p>
<table class="left small">
<tr><th>파일</th><th>내용</th></tr>
<tr><td>data/train.csv</td><td>Kaggle Titanic train.csv (891×12)</td></tr>
<tr><td>src/config.py</td><td>경로, 시드(42), CV 설정, 한글 폰트</td></tr>
<tr><td>src/eda.py</td><td>STEP 01–02: 컬럼 설명, 결측·이상치·상관·분포 분석, 그림 1–6</td></tr>
<tr><td>src/features.py</td><td>TitanicFeatureBuilder, AgeGroupAdder, 대체/인코딩/스케일링/선택 팩토리, build_pipeline()</td></tr>
<tr><td>src/experiments.py</td><td>STEP 03–05: 변수 수 N 곡선, Base~Exp-3, ablation 5종, 스케일링 보충 실험</td></tr>
<tr><td>src/explain.py</td><td>GridSearchCV, ROC/혼동행렬, SHAP, 중요도 비교, FLAML AutoML</td></tr>
<tr><td>run_all.py</td><td>전체 실행 (결과 캐시 재사용, FORCE_RERUN=1로 전체 재계산)</td></tr>
<tr><td>notebooks/titanic_feature_engineering.ipynb</td><td>단계별 실행 결과가 포함된 노트북</td></tr>
<tr><td>outputs/tables, outputs/figures</td><td>모든 실험 결과 CSV와 그림</td></tr>
<tr><td>report/build_report.py</td><td>이 PDF 보고서 생성 스크립트</td></tr>
</table>
<p><code>pip install -r requirements.txt</code> → <code>python run_all.py</code> → <code>python report/build_report.py</code>.
모든 난수는 seed=42로 고정했다. 실행 환경: Python 3.13, scikit-learn 1.9.1, XGBoost 2.1.4, LightGBM 4.7.0, SHAP 0.54.1, FLAML 2.8.0.
FLAML은 시간 예산(90초) 기반이라 실행 환경 속도에 따라 결과가 약간 달라질 수 있다.</p>
</div>
""")

html = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{''.join(H)}</body></html>"
(OUT / "report.html").write_text(html, encoding="utf-8")
HTML(string=html, base_url=str(ROOT)).write_pdf(OUT / "Titanic_Feature_Engineering_Report.pdf")
print("saved:", OUT / "Titanic_Feature_Engineering_Report.pdf")
