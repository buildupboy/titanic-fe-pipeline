"""STEP 03~04: 특성 공학 파이프라인 구성 요소.

모든 전처리는 sklearn Pipeline/ColumnTransformer 안에서 수행되므로
교차검증 시 검증 fold 정보가 학습에 새지 않는다(데이터 누수 방지).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler, OneHotEncoder,
                                   OrdinalEncoder, RobustScaler, StandardScaler, TargetEncoder)

from config import SEED

RAW_NUMERIC = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
TITLE_MAP = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
MAIN_TITLES = ["Mr", "Mrs", "Miss", "Master"]
AGE_BINS = [0, 12, 18, 35, 60, np.inf]           # 아동 / 청소년 / 청년 / 중년 / 노년
AGE_LABELS = ["Child", "Teen", "YoungAdult", "Adult", "Senior"]


# ---------------------------------------------------------------------------
# 1) 파생 변수 생성기
# ---------------------------------------------------------------------------
class TitanicFeatureBuilder(BaseEstimator, TransformerMixin):
    """원본 DataFrame → 모델 입력용 DataFrame.

    add_derived=True 이면 파생 변수 생성:
      Title        : 이름에서 호칭 추출 (Mr/Mrs/Miss/Master/Rare)
      FamilySize   : SibSp + Parch + 1
      IsAlone      : FamilySize == 1
      FarePerPerson: Fare / FamilySize (Fare는 티켓 단위 요금이므로 1인당으로 환산)
      HasCabin     : Cabin 기록 존재 여부 (결측 자체가 정보)
      Deck         : Cabin 첫 글자 (결측은 'U' = Unknown 범주)
    age_by_title=True 이면 Age 결측을 '학습 데이터의 Title별 중앙값'으로 채움(도메인 기반 대체).
    """

    def __init__(self, add_derived=True, age_by_title=False):
        self.add_derived = add_derived
        self.age_by_title = age_by_title

    @staticmethod
    def _title(names: pd.Series) -> pd.Series:
        t = names.str.extract(r",\s*([^\.]+)\.")[0].str.strip().replace(TITLE_MAP)
        return t.where(t.isin(MAIN_TITLES), "Rare")

    def __sklearn_is_fitted__(self):
        return True

    def fit(self, X, y=None):
        if self.age_by_title:
            self.age_medians_ = X.groupby(self._title(X["Name"]))["Age"].median().to_dict()
            self.age_global_median_ = float(X["Age"].median())
        return self

    def transform(self, X):
        X = X.copy()
        out = pd.DataFrame(index=X.index)
        title = self._title(X["Name"])
        age = X["Age"].astype(float)
        if self.age_by_title:
            fill = title.map(self.age_medians_).fillna(self.age_global_median_)
            age = age.fillna(fill)
        out["Pclass"] = X["Pclass"].astype(float)
        out["Sex"] = X["Sex"]
        out["Age"] = age
        out["SibSp"] = X["SibSp"].astype(float)
        out["Parch"] = X["Parch"].astype(float)
        out["Fare"] = X["Fare"].astype(float)
        out["Embarked"] = X["Embarked"]
        if self.add_derived:
            fam = X["SibSp"] + X["Parch"] + 1
            out["Title"] = title
            out["FamilySize"] = fam.astype(float)
            out["IsAlone"] = (fam == 1).astype(float)
            out["FarePerPerson"] = X["Fare"] / fam
            out["HasCabin"] = X["Cabin"].notna().astype(float)
            deck = X["Cabin"].str[0].fillna("U").replace({"T": "U"})
            out["Deck"] = deck
        # sklearn 결측 처리를 위해 pandas.NA 대신 np.nan으로 통일
        for c in out.columns:
            if out[c].dtype == object or str(out[c].dtype).startswith("str"):
                out[c] = out[c].astype(object).where(out[c].notna(), np.nan)
        return out

    def get_feature_names_out(self, input_features=None):
        base = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
        if self.add_derived:
            base += ["Title", "FamilySize", "IsAlone", "FarePerPerson", "HasCabin", "Deck"]
        return np.array(base, dtype=object)


class AgeGroupAdder(BaseEstimator, TransformerMixin):
    """(대체가 끝난) Age 옆에 AgeGroup(0~4 순서형) 컬럼을 추가하는 파생 변수 생성기.
    결측 대체 '이후'에 구간화해야 하므로 Age 전용 서브 파이프라인 안에 둔다."""

    def fit(self, X, y=None):
        self.n_features_in_ = 1
        return self

    def __sklearn_is_fitted__(self):   # 상태가 없는(stateless) 변환기
        return True

    def transform(self, X):
        a = np.asarray(X, dtype=float).reshape(-1, 1)
        grp = np.digitize(a[:, 0], AGE_BINS[1:-1], right=False).reshape(-1, 1).astype(float)
        return np.hstack([a, grp])

    def get_feature_names_out(self, input_features=None):
        return np.array(["Age", "AgeGroup"], dtype=object)


# ---------------------------------------------------------------------------
# 2) 전처리 선택지 팩토리
# ---------------------------------------------------------------------------
def make_imputer(kind: str):
    """수치형 결측 대체 전략."""
    if kind in ("mean", "median", "most_frequent"):
        return SimpleImputer(strategy=kind)
    if kind in ("none", "title_median"):   # none: Base용 센티널 / title_median: Builder에서 이미 처리
        return SimpleImputer(strategy="constant", fill_value=-1)
    raise ValueError(kind)


def make_scaler(kind: str):
    return {"standard": StandardScaler(), "minmax": MinMaxScaler(),
            "robust": RobustScaler(), "none": "passthrough"}[kind]


def make_encoder(kind: str):
    if kind == "onehot":
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if kind == "label":   # 특성용 Label Encoding = OrdinalEncoder (LabelEncoder는 타겟 전용)
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if kind == "target":
        return TargetEncoder(target_type="binary", cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    raise ValueError(kind)


def make_selector(kind: str, k: int):
    if kind == "rf":
        rf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
        return SelectFromModel(rf, max_features=k, threshold=-np.inf)
    if kind == "kbest":
        return SelectKBest(lambda X, y: mutual_info_classif(X, y, random_state=SEED), k=k)
    if kind == "rfe":
        return RFE(LogisticRegression(max_iter=2000), n_features_to_select=k)
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# 3) 전체 파이프라인 조립
# ---------------------------------------------------------------------------
def build_preprocessor(impute="median", encode="onehot", scale="standard",
                       derived=True, age_by_title=False, base=False):
    """FeatureBuilder + ColumnTransformer.

    base=True  : 원본 수치형 5개만 사용, 인코딩·스케일링·통계적 대체 없음 (Base 실험)
    """
    if base:
        builder = TitanicFeatureBuilder(add_derived=False)
        ct = ColumnTransformer(
            [("raw_num", make_imputer("none"), RAW_NUMERIC)],
            remainder="drop", verbose_feature_names_out=False)
        return Pipeline([("build", builder), ("columns", ct)])

    builder = TitanicFeatureBuilder(add_derived=derived, age_by_title=age_by_title)
    num_cols = ["Pclass", "SibSp", "Parch", "Fare"]
    cat_cols = ["Sex", "Embarked"]
    if derived:
        num_cols += ["FamilySize", "IsAlone", "FarePerPerson", "HasCabin"]
        cat_cols += ["Title", "Deck"]

    age_steps = [("impute", make_imputer(impute))]
    if derived:
        age_steps.append(("age_group", AgeGroupAdder()))
    num_steps = [("impute", make_imputer(impute))]
    if scale != "none":   # 'passthrough'를 마지막 단계에 두면 fitted 체크가 실패하므로 단계 자체를 생략
        age_steps.append(("scale", make_scaler(scale)))
        num_steps.append(("scale", make_scaler(scale)))
    num_pipe = Pipeline(num_steps)
    # 범주형은 평균/중앙값이 정의되지 않으므로 항상 최빈값으로 대체
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("encode", make_encoder(encode))])

    ct = ColumnTransformer(
        [("age", Pipeline(age_steps), ["Age"]),
         ("num", num_pipe, num_cols),
         ("cat", cat_pipe, cat_cols)],
        remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("build", builder), ("columns", ct)])


def build_pipeline(model, select=None, k=None, **prep_kwargs):
    steps = [("prep", build_preprocessor(**prep_kwargs))]
    if select:
        steps.append(("select", make_selector(select, k)))
    steps.append(("model", model))
    return Pipeline(steps)
