from __future__ import annotations
from typing import Any
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None
try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None


def get_class_weight() -> str | None:
    return "balanced"


def build_base_tree() -> DecisionTreeClassifier:
    return DecisionTreeClassifier(
        random_state=RANDOM_STATE, class_weight=get_class_weight()
    )


def create_pipeline(estimator: Any, need_scaling: bool) -> Pipeline:
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=False))
    ]
    if need_scaling:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def build_model_configs(
    min_class_count: int,
) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    class_weight = get_class_weight()
    max_neighbors = max(1, min(15, min_class_count * (N_SPLITS - 1) - 1))
    knn_neighbors = [value for value in [1, 3, 5, 7, 9, 11] if value <= max_neighbors]
    if not knn_neighbors:
        knn_neighbors = [1]
    ada_name = "estimator"
    bag_name = "estimator"
    ada_prefix = f"model__{ada_name}__"
    bag_prefix = f"model__{bag_name}__"
    base_tree = build_base_tree()
    configs: dict[str, tuple[Pipeline, dict[str, list[Any]]]] = {
        "LogisticRegression": (
            create_pipeline(
                LogisticRegression(
                    max_iter=5000, class_weight=class_weight, random_state=RANDOM_STATE
                ),
                True,
            ),
            {
                "model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "model__solver": ["liblinear", "lbfgs"],
            },
        ),
        "SVM-linear": (
            create_pipeline(
                SVC(
                    kernel="linear",
                    probability=True,
                    class_weight=class_weight,
                    random_state=RANDOM_STATE,
                ),
                True,
            ),
            {"model__C": [0.01, 0.1, 1.0, 10.0, 100.0]},
        ),
        "SVM-rbf": (
            create_pipeline(
                SVC(
                    kernel="rbf",
                    probability=True,
                    class_weight=class_weight,
                    random_state=RANDOM_STATE,
                ),
                True,
            ),
            {
                "model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "model__gamma": ["scale", "auto", 0.001, 0.01, 0.1],
            },
        ),
        "KNN": (
            create_pipeline(KNeighborsClassifier(), True),
            {
                "model__n_neighbors": knn_neighbors,
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
        ),
        "GaussianNB": (
            create_pipeline(GaussianNB(), True),
            {"model__var_smoothing": [1e-12, 1e-11, 1e-10, 1e-09, 1e-08]},
        ),
        "QuadraticDiscriminantAnalysis": (
            create_pipeline(QuadraticDiscriminantAnalysis(), True),
            {"model__reg_param": [0.0, 0.01, 0.1, 0.5, 0.9]},
        ),
        "DecisionTree": (
            create_pipeline(
                DecisionTreeClassifier(
                    class_weight=class_weight, random_state=RANDOM_STATE
                ),
                False,
            ),
            {
                "model__criterion": ["gini", "entropy", "log_loss"],
                "model__max_depth": [None, 2, 3, 5, 8, 12],
                "model__min_samples_split": [2, 5, 10, 20],
                "model__min_samples_leaf": [1, 2, 5, 10],
            },
        ),
        "RandomForest": (
            create_pipeline(
                RandomForestClassifier(
                    class_weight=class_weight, random_state=RANDOM_STATE, n_jobs=1
                ),
                False,
            ),
            {
                "model__n_estimators": [300, 600],
                "model__max_depth": [None, 3, 5, 8, 12],
                "model__min_samples_leaf": [1, 2, 5],
                "model__max_features": ["sqrt", "log2", None],
            },
        ),
        "ExtraTrees": (
            create_pipeline(
                ExtraTreesClassifier(
                    class_weight=class_weight, random_state=RANDOM_STATE, n_jobs=1
                ),
                False,
            ),
            {
                "model__n_estimators": [300, 600],
                "model__max_depth": [None, 3, 5, 8, 12],
                "model__min_samples_leaf": [1, 2, 5],
                "model__max_features": ["sqrt", "log2", None],
            },
        ),
        "GradientBoosting": (
            create_pipeline(
                GradientBoostingClassifier(random_state=RANDOM_STATE), False
            ),
            {
                "model__n_estimators": [50, 100, 200],
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__max_depth": [1, 2, 3, 5],
                "model__subsample": [0.8, 1.0],
            },
        ),
        "HistGradientBoosting": (
            create_pipeline(
                HistGradientBoostingClassifier(random_state=RANDOM_STATE), False
            ),
            {
                "model__max_iter": [100],
                "model__learning_rate": [0.05],
                "model__max_leaf_nodes": [15],
                "model__l2_regularization": [1.0],
            },
        ),
        "AdaBoost": (
            create_pipeline(
                AdaBoostClassifier(**{ada_name: base_tree}, random_state=RANDOM_STATE),
                False,
            ),
            {
                "model__n_estimators": [50, 100, 200],
                "model__learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
                f"{ada_prefix}max_depth": [1, 2, 3],
                f"{ada_prefix}min_samples_leaf": [1, 2, 5],
            },
        ),
        "XGBoost": (
            create_pipeline(
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="auc",
                    tree_method="hist",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                    verbosity=0,
                )
                if XGBClassifier is not None
                else GaussianNB(),
                False,
            ),
            {
                "model__n_estimators": [100, 300, 600],
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__max_depth": [2, 3, 5, 7],
                "model__min_child_weight": [1, 3, 5],
                "model__subsample": [0.8, 1.0],
                "model__colsample_bytree": [0.8, 1.0],
            },
        ),
        "CatBoost": (
            create_pipeline(
                CatBoostClassifier(
                    loss_function="Logloss",
                    eval_metric="AUC",
                    task_type=CATBOOST_TASK_TYPE,
                    random_seed=RANDOM_STATE,
                    verbose=False,
                    allow_writing_files=False,
                    thread_count=1,
                )
                if CatBoostClassifier is not None
                else GaussianNB(),
                False,
            ),
            {
                "model__iterations": [100, 300, 600],
                "model__depth": [4, 6, 8],
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__l2_leaf_reg": [1.0, 3.0, 10.0],
            },
        ),
        "LightGBM": (
            create_pipeline(
                LGBMClassifier(
                    objective="binary",
                    random_state=RANDOM_STATE,
                    verbosity=-1,
                    n_jobs=1,
                )
                if LGBMClassifier is not None
                else GaussianNB(),
                False,
            ),
            {
                "model__n_estimators": [100, 300, 600],
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__num_leaves": [7, 15, 31],
                "model__max_depth": [-1, 3, 5, 8],
                "model__min_child_samples": [10, 20, 30],
            },
        ),
        "Bagging": (
            create_pipeline(
                BaggingClassifier(
                    **{bag_name: base_tree}, random_state=RANDOM_STATE, n_jobs=1
                ),
                False,
            ),
            {
                "model__n_estimators": [50, 100, 300],
                "model__max_samples": [0.7, 1.0],
                "model__max_features": [0.7, 1.0],
                "model__bootstrap": [True, False],
                f"{bag_prefix}max_depth": [None, 3, 5, 8],
                f"{bag_prefix}min_samples_leaf": [1, 2, 5],
            },
        ),
    }
    if XGBClassifier is None:
        configs.pop("XGBoost", None)
    if CatBoostClassifier is None:
        configs.pop("CatBoost", None)
    if LGBMClassifier is None:
        configs.pop("LightGBM", None)
    return configs


RANDOM_STATE = 42
N_SPLITS = 5
CATBOOST_TASK_TYPE = "CPU"
