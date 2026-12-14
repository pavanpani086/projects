"""Feature preparation shared by fitting, validation and future inference."""

from __future__ import annotations

from numbers import Real
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin, RegressorMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from imblearn.pipeline import Pipeline as SamplingPipeline
from imblearn.over_sampling import SMOTE, SMOTENC

SEED = 20261214
DEFAULT_BASE = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_int_rate",
    "person_home_ownership",
    "loan_intent",
    "cb_person_default_on_file",
]
DEFAULT_FULL = DEFAULT_BASE + ["loan_amnt", "loan_grade", "cb_person_cred_hist_length"]
SCORE_BASE = ["INCOME", "SAVINGS", "DEBT", "CAT_CREDIT_CARD"]
APPROVAL = [
    "age",
    "gender",
    "occupation",
    "education_level",
    "marital_status",
    "income",
    "credit_score",
]


class _CatBoostAdapter(BaseEstimator):
    """Clone-safe sklearn adapter; constructs the native estimator only at fit.

    Some CatBoost releases copy list parameters in their constructor, which
    conflicts with sklearn's strict constructor identity check during cloning.
    """

    def __init__(
        self,
        depth=6,
        learning_rate=0.05,
        iterations=500,
        l2_leaf_reg=3,
        random_seed=SEED,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
        auto_class_weights=None,
        cat_features=None,
        loss_function=None,
    ):
        self.depth = depth
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.l2_leaf_reg = l2_leaf_reg
        self.random_seed = random_seed
        self.thread_count = thread_count
        self.verbose = verbose
        self.allow_writing_files = allow_writing_files
        self.auto_class_weights = auto_class_weights
        self.cat_features = cat_features
        self.loss_function = loss_function

    def fit(self, X, y):
        from catboost import CatBoostClassifier, CatBoostRegressor

        params = {k: v for k, v in self.get_params(deep=False).items() if v is not None}
        estimator = CatBoostClassifier if isinstance(self, ClassifierMixin) else CatBoostRegressor
        self.model_ = estimator(**params).fit(X, y)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.array(X.columns, dtype=object)
        if isinstance(self, ClassifierMixin):
            self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X).ravel()

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_


class CatBoostClassifierAdapter(ClassifierMixin, _CatBoostAdapter):
    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class CatBoostRegressorAdapter(RegressorMixin, _CatBoostAdapter):
    pass


class CreditFeatures(TransformerMixin, BaseEstimator):
    """Stateless rules; learned imputation/encoding happen later inside each fold."""

    def __init__(self, task="default", profile="baseline", categorical_strings=False):
        self.task = task
        self.profile = profile
        self.categorical_strings = categorical_strings

    def fit(self, X, y=None):
        if self.task == "default":
            self.input_columns_ = DEFAULT_BASE if self.profile == "baseline" else DEFAULT_FULL
        elif self.task == "score":
            self.input_columns_ = (
                SCORE_BASE
                if self.profile in ("baseline", "compact")
                else [c for c in X.columns if c not in ("CUST_ID", "CREDIT_SCORE", "DEFAULT")]
            )
        else:
            self.input_columns_ = APPROVAL
        return self

    def transform(self, X):
        missing = set(self.input_columns_) - set(X.columns)
        if missing:
            raise ValueError(f"Missing required input columns: {sorted(missing)}")
        out = X.loc[:, self.input_columns_].copy()
        if self.task == "default":
            age = pd.to_numeric(out.person_age, errors="coerce")
            out["person_age"] = age.where(age.between(18, 100))
            income = pd.to_numeric(out.person_income, errors="coerce")
            out["person_income"] = income.where(income > 0)
            emp = pd.to_numeric(out.person_emp_length, errors="coerce")
            out["person_emp_length"] = emp.where((emp >= 0) & (emp <= out.person_age - 14))
            out["loan_int_rate"] = pd.to_numeric(out.loan_int_rate, errors="coerce").where(
                out.loan_int_rate > 0
            )
            if self.profile != "baseline":
                out["loan_amnt"] = out.loan_amnt.where(out.loan_amnt > 0)
                out["loan_percent_income"] = out.loan_amnt / out.person_income
                hist = pd.to_numeric(out.cb_person_cred_hist_length, errors="coerce")
                out["cb_person_cred_hist_length"] = hist.where(
                    (hist >= 0) & (hist <= out.person_age - 14)
                )
                out["employment_age_ratio"] = out.person_emp_length / out.person_age
                out["history_age_ratio"] = out.cb_person_cred_hist_length / out.person_age
                out["annual_interest_income_ratio"] = (
                    out.loan_percent_income * out.loan_int_rate / 100
                )
                out["log_income"] = np.log1p(out.person_income)
                out["log_loan_amount"] = np.log1p(out.loan_amnt)
        elif self.task == "score" and self.profile != "baseline":
            # Fixed transformations, never fitted using test targets or statistics.
            for col in ["INCOME", "SAVINGS", "DEBT"]:
                out[f"log_{col.lower()}"] = np.log1p(out[col].clip(lower=0))
                out[f"zero_{col.lower()}"] = (out[col] == 0).astype(int)
            for num, den in [("SAVINGS", "INCOME"), ("DEBT", "INCOME"), ("DEBT", "SAVINGS")]:
                out[f"engineered_{num}_{den}"] = (out[num] / out[den].replace(0, np.nan)).clip(
                    0, 100
                )
            out["net_financial_assets"] = out.SAVINGS - out.DEBT
        out = out.replace([np.inf, -np.inf], np.nan)
        # Give each branch a stable categorical schema, including binary indicators.
        if self.task == "score":
            cat_cols = [c for c in out if c.startswith("CAT_")]
        else:
            cat_cols = out.select_dtypes(
                include=["object", "string", "category"]
            ).columns.tolist()
        for col in cat_cols:

            def canonical(v):
                if pd.isna(v):
                    return np.nan
                # A numeric binary form value 1.0 must match training category 1.
                if (
                    self.task == "score"
                    and col != "CAT_GAMBLING"
                    and isinstance(v, Real)
                    and float(v).is_integer()
                ):
                    return str(int(v))
                return str(v).strip()

            out[col] = out[col].map(canonical).astype(object)
        if self.categorical_strings:
            for col in cat_cols:
                out[col] = out[col].fillna("__MISSING__")
        return out


def preprocessor():
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                make_column_selector(dtype_include=np.number),
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                make_column_selector(dtype_exclude=np.number),
            ),
        ],
        sparse_threshold=0,
    )


def regular_pipeline(task, profile, model, smote=False):
    steps = [("features", CreditFeatures(task, profile)), ("preprocess", preprocessor())]
    if smote:
        # Legacy numerical-SMOTE baseline only. Main challengers use no resampling
        # or SMOTENC, which respects categorical membership.
        steps.append(("balance", SMOTE(random_state=SEED, k_neighbors=3)))
    steps.append(("model", model))
    return SamplingPipeline(steps) if smote else Pipeline(steps)


def cat_pipeline(task, profile, model):
    # CatBoost accepts categorical strings and numerical NaNs natively.
    features = CreditFeatures(task, profile, categorical_strings=True)
    from sklearn.base import clone

    # Column names can be determined without learning anything from data values.
    if task == "default":
        cats = ["person_home_ownership", "loan_intent", "cb_person_default_on_file", "loan_grade"]
    elif task == "approval":
        cats = ["gender", "occupation", "education_level", "marital_status"]
    else:
        cats = (
            ["CAT_CREDIT_CARD"]
            if profile == "compact"
            else [
                "CAT_GAMBLING",
                "CAT_DEBT",
                "CAT_CREDIT_CARD",
                "CAT_MORTGAGE",
                "CAT_SAVINGS_ACCOUNT",
                "CAT_DEPENDENTS",
            ]
        )
    model = clone(model).set_params(cat_features=cats)
    return Pipeline([("features", features), ("model", model)])


def mixed_smote_logistic(model):
    nums = ["person_age", "person_income", "person_emp_length", "loan_int_rate"]
    cats = ["person_home_ownership", "loan_intent", "cb_person_default_on_file"]
    before = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                nums,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encode",
                            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                        ),
                    ]
                ),
                cats,
            ),
        ]
    )
    after = ColumnTransformer(
        [
            ("num", "passthrough", [0, 1, 2, 3]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [4, 5, 6]),
        ]
    )
    return SamplingPipeline(
        [
            ("features", CreditFeatures("default", "baseline")),
            ("prepare", before),
            ("balance", SMOTENC(categorical_features=[4, 5, 6], random_state=SEED)),
            ("encode", after),
            ("model", model),
        ]
    )
