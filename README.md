# Titanic 특성 공학(Feature Engineering) 파이프라인 비교 실험

Kaggle Titanic 데이터로 **EDA → 결측치 처리 → 인코딩 → 스케일링 → 파생 변수 → 변수 선택 → 모델 학습·평가** 전체 ML 파이프라인을 구현하고,
전처리 전략에 따른 성능 차이를 비교·분석한 과제입니다. 보고서: [`report/Titanic_Feature_Engineering_Report.pdf`](report/Titanic_Feature_Engineering_Report.pdf)

## 핵심 결과

| 실험 | 결측치 | 인코딩 | 스케일링 | 변수 선택 | 4개 모델 평균 CV Acc | 평균 CV ROC-AUC | 평균 Test Acc |
|---|---|---|---|---|---|---|---|
| Base | 없음 | 없음 | 없음 | X | 0.7204 | 0.7571 | 0.6439 |
| Exp-1 | Mean | One-Hot | Standard | X | 0.8194 | **0.8732** | **0.8128** |
| Exp-2 | Median | Label | MinMax | O (상위 7) | 0.8118 | 0.8657 | 0.8003 |
| Exp-3 | Most Frequent | One-Hot | Robust | O (상위 12) | **0.8222** | 0.8707 | 0.8087 |

- CV = train 712명 내부 RepeatedStratifiedKFold(5×3), Test = 179명 hold-out
- 범주형 활용 + 파생 변수로 평균 CV ROC-AUC **0.757 → 0.875**. 파생 변수(Title 등)가 SHAP 중요도의 51% 차지
- 결측 대체·스케일링 방법 차이는 트리 모델에서 ±0.005 이내 (fold 표준편차 ≈ 0.03보다 작음)
- One-Hot은 선형 모델에만 확실히 유리, RandomForest는 Target 인코딩이 가장 좋음
- 변수 선택(28→12개)은 성능 유지 + 과적합 갭 소폭 감소. 과적합 감소는 GridSearchCV의 규제 파라미터가 더 효과적

## 구현 내용

- **Pipeline 객체**: `TitanicFeatureBuilder`(파생 변수) → `ColumnTransformer`(대체/인코딩/스케일링) → `SelectFromModel` → 모델.
  모든 전처리가 CV fold 안에서 학습되어 데이터 누수 없음
- **파생 변수 7개**: Title, FamilySize, IsAlone, FarePerPerson, HasCabin, Deck, AgeGroup
- **비교 실험**: 결측(Mean/Median/Most Frequent/Title별 Median), 인코딩(One-Hot/Label/Target), 스케일링(None/Standard/MinMax/Robust),
  변수 선택(RF Importance/SelectKBest/RFE, 상위 N 곡선)
- **모델**: Logistic Regression, Random Forest, XGBoost, LightGBM — Accuracy/Precision/Recall/F1/ROC-AUC
- **가산점**: GridSearchCV, SHAP(beeswarm/dependence/waterfall), 중요도 3종 비교(Gain/SHAP/Permutation), FLAML AutoML 비교

## 실행 방법

```bash
pip install -r requirements.txt
python run_all.py                 # EDA → 실험 → 튜닝/SHAP/AutoML (캐시된 결과 재사용)
FORCE_RERUN=1 python run_all.py   # 캐시 무시하고 전체 재계산 (2코어 기준 약 30분)
python report/build_report.py     # PDF 보고서 재생성
```

단계별 실행 결과는 [`notebooks/titanic_feature_engineering.ipynb`](notebooks/titanic_feature_engineering.ipynb)에서 볼 수 있습니다. 모든 난수 seed=42.

## 디렉터리 구조

```
├── data/train.csv                 # Kaggle Titanic train.csv (891×12)
├── src/
│   ├── config.py                  # 경로, 시드, CV 설정, 한글 폰트
│   ├── eda.py                     # STEP 01–02 데이터 준비 & EDA
│   ├── features.py                # STEP 03 파생 변수 · 전처리 · 파이프라인 조립
│   ├── experiments.py             # STEP 03–05 비교 실험 · 변수 선택 · 모델 평가
│   └── explain.py                 # GridSearchCV · SHAP · 중요도 · AutoML
├── notebooks/titanic_feature_engineering.ipynb
├── outputs/figures/               # 그림 15종
├── outputs/tables/                # 실험 결과 CSV/JSON
├── report/                        # PDF 보고서와 생성 스크립트
├── run_all.py
└── requirements.txt
```

## 환경

Python 3.13 · pandas 3.0 · scikit-learn 1.9.1 · XGBoost 2.1.4 · LightGBM 4.7.0 · SHAP 0.54.1 · FLAML 2.8.0

데이터 출처: [Kaggle — Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/data)
