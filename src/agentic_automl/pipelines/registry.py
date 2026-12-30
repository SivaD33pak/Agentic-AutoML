"""P1.2 & P1.4 — Curated allowlisted component registry and search metadata."""

from __future__ import annotations

from collections.abc import Mapping
from importlib import metadata as importlib_metadata
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import (
    SelectKBest,
    VarianceThreshold,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from agentic_automl.contracts import ErrorCategory
from agentic_automl.pipelines.errors import (
    PipelineError,
    PipelineErrorCode,
    make_pipeline_error,
)
from agentic_automl.pipelines.schemas import (
    REGISTRY_VERSION,
    ComponentCategory,
    ComponentRole,
    ParameterValueType,
    PipelineTaskType,
    SearchSpaceKind,
)

_SCORE_FUNC_MAP = {
    "f_classif": f_classif,
    "mutual_info_classif": mutual_info_classif,
    "f_regression": f_regression,
    "mutual_info_regression": mutual_info_regression,
}


class ParameterSearchSpace(BaseModel):
    """M2-consumable bounded search-space declaration owned by P1 (no HPO policy)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: SearchSpaceKind
    low: int | float | None = None
    high: int | float | None = None
    step: int | float | None = None
    choices: tuple[Any, ...] = ()

    @model_validator(mode="after")
    def _validate_search_space(self) -> ParameterSearchSpace:
        if self.kind == SearchSpaceKind.CATEGORICAL:
            if not self.choices:
                raise ValueError("CATEGORICAL search space requires non-empty choices")
        else:
            if self.low is None or self.high is None:
                raise ValueError(f"{self.kind.value} search space requires low and high")
            if float(self.low) >= float(self.high):
                raise ValueError("search space low must be strictly less than high")
            if self.kind == SearchSpaceKind.FLOAT_LOG_UNIFORM and float(self.low) <= 0.0:
                raise ValueError("FLOAT_LOG_UNIFORM requires low > 0")
        return self


class ParameterSpec(BaseModel):
    """Authoritative specification and validation constraints for one component parameter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=64)
    value_type: ParameterValueType
    default: Any = None
    required: bool = False
    nullable: bool = False
    min_value: int | float | None = None
    max_value: int | float | None = None
    choices: tuple[Any, ...] = ()
    tunable: bool = False
    search_space: ParameterSearchSpace | None = None
    description: str = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def _validate_param_spec(self) -> ParameterSpec:
        if self.tunable and self.search_space is None:
            raise ValueError(f"Tunable parameter '{self.name}' must define search_space")
        if not self.tunable and self.search_space is not None:
            raise ValueError(f"Non-tunable parameter '{self.name}' must not define search_space")
        return self


class ComponentMetadata(BaseModel):
    """Curated registry metadata for one allowlisted MVP component."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    component_id: str = Field(min_length=2, max_length=64)
    display_name: str = Field(min_length=2, max_length=128)
    category: ComponentCategory
    role: ComponentRole
    supported_tasks: tuple[PipelineTaskType, ...] = Field(min_length=1)
    accepted_input_dtypes: tuple[str, ...] = Field(min_length=1)
    output_representation: str = Field(min_length=1, max_length=64)
    supports_missing_values: bool = False
    requires_no_missing: bool = False
    requires_dense_input: bool = False
    supports_sparse_input: bool = True
    supports_random_state: bool = False
    fixed_params: dict[str, Any] = Field(default_factory=dict)
    parameters: tuple[ParameterSpec, ...] = ()
    required_dependency: str = Field(default="scikit-learn", min_length=1, max_length=64)
    min_dependency_version: str = Field(default="1.5.0", min_length=1, max_length=32)
    resource_notes: str = Field(min_length=1, max_length=256)

    def parameter_map(self) -> dict[str, ParameterSpec]:
        """Return mapping of parameter name -> ParameterSpec."""
        return {spec.name: spec for spec in self.parameters}

    def tunable_parameters(self) -> tuple[ParameterSpec, ...]:
        """Return parameters marked tunable for M2 search-space consumption."""
        return tuple(p for p in self.parameters if p.tunable)


_ALL_TASKS = (
    PipelineTaskType.BINARY_CLASSIFICATION,
    PipelineTaskType.MULTICLASS_CLASSIFICATION,
    PipelineTaskType.REGRESSION,
)
_CLASSIFICATION_TASKS = (
    PipelineTaskType.BINARY_CLASSIFICATION,
    PipelineTaskType.MULTICLASS_CLASSIFICATION,
)
_REGRESSION_TASKS = (PipelineTaskType.REGRESSION,)

_COMPONENT_CLASSES: dict[str, type[Any]] = {
    # Numerical imputation
    "num_imputer_mean": SimpleImputer,
    "num_imputer_median": SimpleImputer,
    "num_imputer_most_frequent": SimpleImputer,
    # Categorical imputation
    "cat_imputer_most_frequent": SimpleImputer,
    "cat_imputer_constant": SimpleImputer,
    # Encoding
    "encoder_onehot": OneHotEncoder,
    "encoder_ordinal": OrdinalEncoder,
    # Scaling
    "scaler_standard": StandardScaler,
    "scaler_minmax": MinMaxScaler,
    "scaler_robust": RobustScaler,
    # Feature selection
    "selector_variance_threshold": VarianceThreshold,
    "selector_select_k_best": SelectKBest,
    # Classification estimators (7)
    "clf_logistic_regression": LogisticRegression,
    "clf_decision_tree": DecisionTreeClassifier,
    "clf_random_forest": RandomForestClassifier,
    "clf_extra_trees": ExtraTreesClassifier,
    "clf_knn": KNeighborsClassifier,
    "clf_svc": SVC,
    "clf_hist_gradient_boosting": HistGradientBoostingClassifier,
    # Regression estimators (9)
    "reg_linear_regression": LinearRegression,
    "reg_ridge": Ridge,
    "reg_lasso": Lasso,
    "reg_decision_tree": DecisionTreeRegressor,
    "reg_random_forest": RandomForestRegressor,
    "reg_extra_trees": ExtraTreesRegressor,
    "reg_knn": KNeighborsRegressor,
    "reg_svr": SVR,
    "reg_hist_gradient_boosting": HistGradientBoostingRegressor,
}


def _build_default_catalog() -> tuple[ComponentMetadata, ...]:
    """Build the curated 28-component MVP catalogue per P1 Sections 5.2-5.4."""
    return (
        # --- Numerical Imputation (3) ---
        ComponentMetadata(
            component_id="num_imputer_mean",
            display_name="Numerical Mean Imputer",
            category=ComponentCategory.NUMERICAL_IMPUTATION,
            role=ComponentRole.NUMERICAL_IMPUTER,
            supported_tasks=_ALL_TASKS,
            accepted_input_dtypes=("integer", "float", "boolean"),
            output_representation="dense_numeric",
            supports_missing_values=True,
            fixed_params={"strategy": "mean"},
            parameters=(
                ParameterSpec(
                    name="add_indicator",
                    value_type=ParameterValueType.BOOL,
                    default=False,
                    description="Append binary missingness indicator columns",
                ),
            ),
            resource_notes="Low CPU/RAM; fits per-column mean on training folds.",
        ),
        ComponentMetadata(
            component_id="num_imputer_median",
            display_name="Numerical Median Imputer",
            category=ComponentCategory.NUMERICAL_IMPUTATION,
            role=ComponentRole.NUMERICAL_IMPUTER,
            supported_tasks=_ALL_TASKS,
            accepted_input_dtypes=("integer", "float", "boolean"),
            output_representation="dense_numeric",
            supports_missing_values=True,
            fixed_params={"strategy": "median"},
            parameters=(
                ParameterSpec(
                    name="add_indicator",
                    value_type=ParameterValueType.BOOL,
                    default=False,
                    description="Append binary missingness indicator columns",
                ),
            ),
            resource_notes="Robust to skewed outliers; slightly higher memory for sorting.",
        ),
        ComponentMetadata(
            component_id="num_imputer_most_frequent",
            display_name="Numerical Most-Frequent Imputer",
            category=ComponentCategory.NUMERICAL_IMPUTATION,
            role=ComponentRole.NUMERICAL_IMPUTER,
            supported_tasks=_ALL_TASKS,
            accepted_input_dtypes=("integer", "float", "boolean"),
            output_representation="dense_numeric",
            supports_missing_values=True,
            fixed_params={"strategy": "most_frequent"},
            parameters=(
                ParameterSpec(
                    name="add_indicator",
                    value_type=ParameterValueType.BOOL,
                    default=False,
                    description="Append binary missingness indicator columns",
                ),
            ),
            resource_notes="Low CPU/RAM; suitable for discrete numeric or boolean features.",
        ),
        # --- Categorical Imputation (2) ---
        ComponentMetadata(
            component_id="cat_imputer_most_frequent",
            display_name="Categorical Most-Frequent Imputer",
            category=ComponentCategory.CATEGORICAL_IMPUTATION,
            role=ComponentRole.CATEGORICAL_IMPUTER,
            supported_tasks=_ALL_TASKS,
            accepted_input_dtypes=("categorical", "boolean", "text_like", "date_like"),
            output_representation="categorical_encoded_ready",
            supports_missing_values=True,
            fixed_params={"strategy": "most_frequent"},
            parameters=(
                ParameterSpec(
                    name="add_indicator",
                    value_type=ParameterValueType.BOOL,
                    default=False,
                    description="Append binary missingness indicator columns",
                ),
            ),
            resource_notes="Low CPU/RAM; replaces missing values with training mode.",
        ),
        ComponentMetadata(
            component_id="cat_imputer_constant",
            display_name="Categorical Constant Imputer",
            category=ComponentCategory.CATEGORICAL_IMPUTATION,
            role=ComponentRole.CATEGORICAL_IMPUTER,
            supported_tasks=_ALL_TASKS,
            accepted_input_dtypes=("categorical", "boolean", "text_like", "date_like"),
            output_representation="categorical_encoded_ready",
            supports_missing_values=True,
            fixed_params={"strategy": "constant"},
            parameters=(
                ParameterSpec(
                    name="fill_value",
                    value_type=ParameterValueType.STRING,
                    default="__missing__",
                    description="Constant string token used for missing categorical values",
                ),
            ),
            resource_notes="Low CPU/RAM; preserves missingness as an explicit category.",
        ),
        # --- Encoding (2) ---
        ComponentMetadata(
            component_id="encoder_onehot",
            display_name="One-Hot Encoder",
            category=ComponentCategory.ENCODING,
            role=ComponentRole.ENCODER,
            supported_tasks=_ALL_TASKS,
            accepted_input_dtypes=("categorical", "boolean", "text_like", "date_like"),
            output_representation="numeric_matrix",
            supports_missing_values=False,
            parameters=(
                ParameterSpec(
                    name="handle_unknown",
                    value_type=ParameterValueType.ENUM,
                    default="ignore",
                    choices=("ignore", "infrequent_if_exist"),
                    description="Strategy for unseen categories in validation/test partitions",
                ),
                ParameterSpec(
                    name="sparse_output",
                    value_type=ParameterValueType.BOOL,
                    default=False,
                    description="Return sparse matrix when True or dense array when False",
                ),
                ParameterSpec(
                    name="max_categories",
                    value_type=ParameterValueType.INT,
                    default=None,
                    nullable=True,
                    min_value=2,
                    max_value=500,
                    description="Optional cap on encoded categories per feature",
                ),
            ),
            resource_notes="High cardinality widens feature space; bound via max_categories.",
        ),
        ComponentMetadata(
            component_id="encoder_ordinal",
            display_name="Ordinal Encoder",
            category=ComponentCategory.ENCODING,
            role=ComponentRole.ENCODER,
            supported_tasks=_ALL_TASKS,
            accepted_input_dtypes=("categorical", "boolean", "text_like", "date_like"),
            output_representation="dense_numeric",
            supports_missing_values=False,
            parameters=(
                ParameterSpec(
                    name="categories",
                    value_type=ParameterValueType.STRING_LIST_LIST,
                    required=True,
                    description=(
                        "Explicitly declared category order per categorical column "
                        "(never inferred)"
                    ),
                ),
                ParameterSpec(
                    name="handle_unknown",
                    value_type=ParameterValueType.ENUM,
                    default="use_encoded_value",
                    choices=("use_encoded_value", "error"),
                    description="Strategy for unseen categories during transform",
                ),
                ParameterSpec(
                    name="unknown_value",
                    value_type=ParameterValueType.INT,
                    default=-1,
                    min_value=-1000,
                    max_value=1000,
                    description="Numeric code assigned when handle_unknown='use_encoded_value'",
                ),
            ),
            resource_notes="Low memory; requires explicit user/plan category order.",
        ),
        # --- Scaling (3) ---
        ComponentMetadata(
            component_id="scaler_standard",
            display_name="Standard Scaler",
            category=ComponentCategory.SCALING,
            role=ComponentRole.SCALER,
            supported_tasks=_ALL_TASKS,
            accepted_input_dtypes=("integer", "float", "boolean"),
            output_representation="dense_numeric",
            supports_missing_values=False,
            parameters=(
                ParameterSpec(
                    name="with_mean",
                    value_type=ParameterValueType.BOOL,
                    default=True,
                    description="Center data before scaling",
                ),
                ParameterSpec(
                    name="with_std",
                    value_type=ParameterValueType.BOOL,
                    default=True,
                    description="Scale data to unit variance",
                ),
            ),
            resource_notes="Negligible CPU/RAM; recommended for linear, SVM, and KNN models.",
        ),
        ComponentMetadata(
            component_id="scaler_minmax",
            display_name="MinMax Scaler",
            category=ComponentCategory.SCALING,
            role=ComponentRole.SCALER,
            supported_tasks=_ALL_TASKS,
            accepted_input_dtypes=("integer", "float", "boolean"),
            output_representation="dense_numeric",
            supports_missing_values=False,
            parameters=(
                ParameterSpec(
                    name="clip",
                    value_type=ParameterValueType.BOOL,
                    default=False,
                    description="Clip transformed values to [0, 1]",
                ),
            ),
            resource_notes="Negligible CPU/RAM; sensitive to extreme numeric outliers.",
        ),
        ComponentMetadata(
            component_id="scaler_robust",
            display_name="Robust Scaler",
            category=ComponentCategory.SCALING,
            role=ComponentRole.SCALER,
            supported_tasks=_ALL_TASKS,
            accepted_input_dtypes=("integer", "float", "boolean"),
            output_representation="dense_numeric",
            supports_missing_values=False,
            parameters=(
                ParameterSpec(
                    name="with_centering",
                    value_type=ParameterValueType.BOOL,
                    default=True,
                    description="Center data using median before scaling",
                ),
                ParameterSpec(
                    name="with_scaling",
                    value_type=ParameterValueType.BOOL,
                    default=True,
                    description="Scale data using interquartile range",
                ),
            ),
            resource_notes="Negligible CPU/RAM; robust to outliers.",
        ),
        # --- Feature Selection (2) ---
        ComponentMetadata(
            component_id="selector_variance_threshold",
            display_name="Variance Threshold Selector",
            category=ComponentCategory.FEATURE_SELECTION,
            role=ComponentRole.FEATURE_SELECTOR,
            supported_tasks=_ALL_TASKS,
            accepted_input_dtypes=("numeric_matrix",),
            output_representation="numeric_matrix",
            supports_missing_values=False,
            parameters=(
                ParameterSpec(
                    name="threshold",
                    value_type=ParameterValueType.FLOAT,
                    default=0.0,
                    min_value=0.0,
                    max_value=100.0,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.FLOAT_UNIFORM, low=0.0, high=0.5
                    ),
                    description="Features with training-set variance <= threshold are removed",
                ),
            ),
            resource_notes="Fast unsupervised filter fitted strictly inside training folds.",
        ),
        ComponentMetadata(
            component_id="selector_select_k_best",
            display_name="SelectKBest Univariate Selector",
            category=ComponentCategory.FEATURE_SELECTION,
            role=ComponentRole.FEATURE_SELECTOR,
            supported_tasks=_ALL_TASKS,
            accepted_input_dtypes=("numeric_matrix",),
            output_representation="numeric_matrix",
            supports_missing_values=False,
            parameters=(
                ParameterSpec(
                    name="k",
                    value_type=ParameterValueType.INT,
                    default=10,
                    min_value=1,
                    max_value=10_000,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=2, high=50, step=1
                    ),
                    description="Number of top features to retain",
                ),
                ParameterSpec(
                    name="score_func",
                    value_type=ParameterValueType.ENUM,
                    default="f_classif",
                    choices=(
                        "f_classif",
                        "mutual_info_classif",
                        "f_regression",
                        "mutual_info_regression",
                    ),
                    description="Univariate scoring function compatible with task type",
                ),
            ),
            resource_notes="Supervised filter fitted strictly inside training folds.",
        ),
        # --- Classification Estimators (7) ---
        ComponentMetadata(
            component_id="clf_logistic_regression",
            display_name="Logistic Regression Classifier",
            category=ComponentCategory.CLASSIFICATION_ESTIMATOR,
            role=ComponentRole.ESTIMATOR,
            supported_tasks=_CLASSIFICATION_TASKS,
            accepted_input_dtypes=("numeric_matrix",),
            output_representation="class_predictions",
            requires_no_missing=True,
            supports_random_state=True,
            parameters=(
                ParameterSpec(
                    name="C",
                    value_type=ParameterValueType.FLOAT,
                    default=1.0,
                    min_value=1e-4,
                    max_value=1e4,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.FLOAT_LOG_UNIFORM, low=1e-3, high=100.0
                    ),
                    description="Inverse regularization strength",
                ),
                ParameterSpec(
                    name="l1_ratio",
                    value_type=ParameterValueType.FLOAT,
                    default=0.0,
                    min_value=0.0,
                    max_value=1.0,
                    description="Elastic-Net mixing parameter (0=L2, 1=L1 for saga solver)",
                ),
                ParameterSpec(
                    name="solver",
                    value_type=ParameterValueType.ENUM,
                    default="lbfgs",
                    choices=("lbfgs", "liblinear", "newton-cg", "newton-cholesky", "sag", "saga"),
                    description="Optimization algorithm",
                ),
                ParameterSpec(
                    name="max_iter",
                    value_type=ParameterValueType.INT,
                    default=1000,
                    min_value=50,
                    max_value=10_000,
                    description="Maximum optimizer iterations",
                ),
                ParameterSpec(
                    name="class_weight",
                    value_type=ParameterValueType.ENUM,
                    default=None,
                    nullable=True,
                    choices=("balanced",),
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.CATEGORICAL, choices=(None, "balanced")
                    ),
                    description="Optional class weighting for imbalanced targets",
                ),
            ),
            resource_notes="Fast linear baseline; benefits from feature scaling.",
        ),
        ComponentMetadata(
            component_id="clf_decision_tree",
            display_name="Decision Tree Classifier",
            category=ComponentCategory.CLASSIFICATION_ESTIMATOR,
            role=ComponentRole.ESTIMATOR,
            supported_tasks=_CLASSIFICATION_TASKS,
            accepted_input_dtypes=("numeric_matrix",),
            output_representation="class_predictions",
            requires_no_missing=True,
            supports_random_state=True,
            parameters=(
                ParameterSpec(
                    name="criterion",
                    value_type=ParameterValueType.ENUM,
                    default="gini",
                    choices=("gini", "entropy", "log_loss"),
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.CATEGORICAL, choices=("gini", "entropy", "log_loss")
                    ),
                    description="Split quality metric",
                ),
                ParameterSpec(
                    name="max_depth",
                    value_type=ParameterValueType.INT,
                    default=None,
                    nullable=True,
                    min_value=1,
                    max_value=64,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=2, high=30, step=1
                    ),
                    description="Maximum tree depth",
                ),
                ParameterSpec(
                    name="min_samples_split",
                    value_type=ParameterValueType.INT,
                    default=2,
                    min_value=2,
                    max_value=100,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=2, high=20, step=1
                    ),
                    description="Minimum samples required to split an internal node",
                ),
                ParameterSpec(
                    name="min_samples_leaf",
                    value_type=ParameterValueType.INT,
                    default=1,
                    min_value=1,
                    max_value=100,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=1, high=20, step=1
                    ),
                    description="Minimum samples required at a leaf node",
                ),
                ParameterSpec(
                    name="class_weight",
                    value_type=ParameterValueType.ENUM,
                    default=None,
                    nullable=True,
                    choices=("balanced",),
                    description="Optional class balancing",
                ),
            ),
            resource_notes=(
                "Very fast single-tree model; prone to overfitting without depth limits."
            ),
        ),
        ComponentMetadata(
            component_id="clf_random_forest",
            display_name="Random Forest Classifier",
            category=ComponentCategory.CLASSIFICATION_ESTIMATOR,
            role=ComponentRole.ESTIMATOR,
            supported_tasks=_CLASSIFICATION_TASKS,
            accepted_input_dtypes=("numeric_matrix",),
            output_representation="class_predictions",
            requires_no_missing=True,
            supports_random_state=True,
            parameters=(
                ParameterSpec(
                    name="n_estimators",
                    value_type=ParameterValueType.INT,
                    default=100,
                    min_value=10,
                    max_value=500,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=50, high=300, step=25
                    ),
                    description="Number of trees in the forest",
                ),
                ParameterSpec(
                    name="max_depth",
                    value_type=ParameterValueType.INT,
                    default=None,
                    nullable=True,
                    min_value=1,
                    max_value=64,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=3, high=30, step=1
                    ),
                    description="Maximum depth of each tree",
                ),
                ParameterSpec(
                    name="min_samples_leaf",
                    value_type=ParameterValueType.INT,
                    default=1,
                    min_value=1,
                    max_value=100,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=1, high=15, step=1
                    ),
                    description="Minimum samples at a leaf node",
                ),
                ParameterSpec(
                    name="max_features",
                    value_type=ParameterValueType.ENUM,
                    default="sqrt",
                    nullable=True,
                    choices=("sqrt", "log2"),
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.CATEGORICAL, choices=("sqrt", "log2")
                    ),
                    description="Features considered per split",
                ),
                ParameterSpec(
                    name="class_weight",
                    value_type=ParameterValueType.ENUM,
                    default=None,
                    nullable=True,
                    choices=("balanced", "balanced_subsample"),
                    description="Optional class weighting",
                ),
            ),
            resource_notes="Moderate CPU/RAM; strong non-linear tabular baseline.",
        ),
        ComponentMetadata(
            component_id="clf_extra_trees",
            display_name="Extra Trees Classifier",
            category=ComponentCategory.CLASSIFICATION_ESTIMATOR,
            role=ComponentRole.ESTIMATOR,
            supported_tasks=_CLASSIFICATION_TASKS,
            accepted_input_dtypes=("numeric_matrix",),
            output_representation="class_predictions",
            requires_no_missing=True,
            supports_random_state=True,
            parameters=(
                ParameterSpec(
                    name="n_estimators",
                    value_type=ParameterValueType.INT,
                    default=100,
                    min_value=10,
                    max_value=500,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=50, high=300, step=25
                    ),
                    description="Number of randomized trees",
                ),
                ParameterSpec(
                    name="max_depth",
                    value_type=ParameterValueType.INT,
                    default=None,
                    nullable=True,
                    min_value=1,
                    max_value=64,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=3, high=30, step=1
                    ),
                    description="Maximum depth of each tree",
                ),
                ParameterSpec(
                    name="min_samples_leaf",
                    value_type=ParameterValueType.INT,
                    default=1,
                    min_value=1,
                    max_value=100,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=1, high=15, step=1
                    ),
                    description="Minimum samples at a leaf node",
                ),
                ParameterSpec(
                    name="class_weight",
                    value_type=ParameterValueType.ENUM,
                    default=None,
                    nullable=True,
                    choices=("balanced", "balanced_subsample"),
                    description="Optional class weighting",
                ),
            ),
            resource_notes="Often faster than Random Forest with extra randomization.",
        ),
        ComponentMetadata(
            component_id="clf_knn",
            display_name="K-Nearest Neighbours Classifier",
            category=ComponentCategory.CLASSIFICATION_ESTIMATOR,
            role=ComponentRole.ESTIMATOR,
            supported_tasks=_CLASSIFICATION_TASKS,
            accepted_input_dtypes=("numeric_matrix",),
            output_representation="class_predictions",
            requires_no_missing=True,
            supports_random_state=False,
            parameters=(
                ParameterSpec(
                    name="n_neighbors",
                    value_type=ParameterValueType.INT,
                    default=5,
                    min_value=1,
                    max_value=100,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=1, high=35, step=2
                    ),
                    description="Number of nearest neighbors",
                ),
                ParameterSpec(
                    name="weights",
                    value_type=ParameterValueType.ENUM,
                    default="uniform",
                    choices=("uniform", "distance"),
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.CATEGORICAL, choices=("uniform", "distance")
                    ),
                    description="Neighbor weight function",
                ),
                ParameterSpec(
                    name="p",
                    value_type=ParameterValueType.INT,
                    default=2,
                    min_value=1,
                    max_value=5,
                    description="Minkowski distance power parameter",
                ),
            ),
            resource_notes="Sensitive to feature scale and slow on large row counts.",
        ),
        ComponentMetadata(
            component_id="clf_svc",
            display_name="Support Vector Classifier",
            category=ComponentCategory.CLASSIFICATION_ESTIMATOR,
            role=ComponentRole.ESTIMATOR,
            supported_tasks=_CLASSIFICATION_TASKS,
            accepted_input_dtypes=("numeric_matrix",),
            output_representation="class_predictions",
            requires_no_missing=True,
            supports_random_state=True,
            parameters=(
                ParameterSpec(
                    name="C",
                    value_type=ParameterValueType.FLOAT,
                    default=1.0,
                    min_value=1e-4,
                    max_value=1e4,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.FLOAT_LOG_UNIFORM, low=1e-2, high=100.0
                    ),
                    description="Regularization parameter",
                ),
                ParameterSpec(
                    name="kernel",
                    value_type=ParameterValueType.ENUM,
                    default="rbf",
                    choices=("linear", "poly", "rbf", "sigmoid"),
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.CATEGORICAL, choices=("linear", "rbf")
                    ),
                    description="Kernel type",
                ),
                ParameterSpec(
                    name="gamma",
                    value_type=ParameterValueType.ENUM,
                    default="scale",
                    choices=("scale", "auto"),
                    description="Kernel coefficient mode",
                ),
                ParameterSpec(
                    name="probability",
                    value_type=ParameterValueType.BOOL,
                    default=True,
                    description="Enable Platt probability calibration for ROC/AUC scoring",
                ),
                ParameterSpec(
                    name="class_weight",
                    value_type=ParameterValueType.ENUM,
                    default=None,
                    nullable=True,
                    choices=("balanced",),
                    description="Optional class weighting",
                ),
            ),
            resource_notes="Scales super-linearly with rows; best on small/medium datasets.",
        ),
        ComponentMetadata(
            component_id="clf_hist_gradient_boosting",
            display_name="Histogram Gradient Boosting Classifier",
            category=ComponentCategory.CLASSIFICATION_ESTIMATOR,
            role=ComponentRole.ESTIMATOR,
            supported_tasks=_CLASSIFICATION_TASKS,
            accepted_input_dtypes=("dense_numeric",),
            output_representation="class_predictions",
            supports_missing_values=True,
            requires_no_missing=False,
            requires_dense_input=True,
            supports_sparse_input=False,
            supports_random_state=True,
            parameters=(
                ParameterSpec(
                    name="learning_rate",
                    value_type=ParameterValueType.FLOAT,
                    default=0.1,
                    min_value=1e-3,
                    max_value=1.0,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.FLOAT_LOG_UNIFORM, low=1e-2, high=0.3
                    ),
                    description="Boosting learning rate",
                ),
                ParameterSpec(
                    name="max_iter",
                    value_type=ParameterValueType.INT,
                    default=100,
                    min_value=10,
                    max_value=500,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=50, high=300, step=25
                    ),
                    description="Maximum boosting iterations",
                ),
                ParameterSpec(
                    name="max_leaf_nodes",
                    value_type=ParameterValueType.INT,
                    default=31,
                    nullable=True,
                    min_value=2,
                    max_value=255,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=15, high=127, step=4
                    ),
                    description="Maximum leaves per tree",
                ),
                ParameterSpec(
                    name="max_depth",
                    value_type=ParameterValueType.INT,
                    default=None,
                    nullable=True,
                    min_value=1,
                    max_value=32,
                    description="Optional maximum tree depth",
                ),
                ParameterSpec(
                    name="min_samples_leaf",
                    value_type=ParameterValueType.INT,
                    default=20,
                    min_value=1,
                    max_value=200,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=5, high=50, step=5
                    ),
                    description="Minimum samples per leaf",
                ),
                ParameterSpec(
                    name="l2_regularization",
                    value_type=ParameterValueType.FLOAT,
                    default=0.0,
                    min_value=0.0,
                    max_value=100.0,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.FLOAT_UNIFORM, low=0.0, high=10.0
                    ),
                    description="L2 leaf regularization",
                ),
            ),
            resource_notes="Requires dense matrix; handles native NaNs on numerical columns.",
        ),
        # --- Regression Estimators (9) ---
        ComponentMetadata(
            component_id="reg_linear_regression",
            display_name="Linear Regression",
            category=ComponentCategory.REGRESSION_ESTIMATOR,
            role=ComponentRole.ESTIMATOR,
            supported_tasks=_REGRESSION_TASKS,
            accepted_input_dtypes=("numeric_matrix",),
            output_representation="continuous_predictions",
            requires_no_missing=True,
            supports_random_state=False,
            parameters=(
                ParameterSpec(
                    name="fit_intercept",
                    value_type=ParameterValueType.BOOL,
                    default=True,
                    description="Calculate intercept for linear model",
                ),
                ParameterSpec(
                    name="positive",
                    value_type=ParameterValueType.BOOL,
                    default=False,
                    description="Force coefficients to be positive",
                ),
            ),
            resource_notes="Very fast OLS regression baseline.",
        ),
        ComponentMetadata(
            component_id="reg_ridge",
            display_name="Ridge Regressor",
            category=ComponentCategory.REGRESSION_ESTIMATOR,
            role=ComponentRole.ESTIMATOR,
            supported_tasks=_REGRESSION_TASKS,
            accepted_input_dtypes=("numeric_matrix",),
            output_representation="continuous_predictions",
            requires_no_missing=True,
            supports_random_state=True,
            parameters=(
                ParameterSpec(
                    name="alpha",
                    value_type=ParameterValueType.FLOAT,
                    default=1.0,
                    min_value=1e-4,
                    max_value=1e4,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.FLOAT_LOG_UNIFORM, low=1e-3, high=100.0
                    ),
                    description="L2 regularization strength",
                ),
                ParameterSpec(
                    name="fit_intercept",
                    value_type=ParameterValueType.BOOL,
                    default=True,
                    description="Calculate intercept",
                ),
                ParameterSpec(
                    name="solver",
                    value_type=ParameterValueType.ENUM,
                    default="auto",
                    choices=("auto", "svd", "cholesky", "lsqr", "sparse_cg", "sag", "saga"),
                    description="Solver used in computational routines",
                ),
            ),
            resource_notes="Fast L2-regularized regression; benefits from scaling.",
        ),
        ComponentMetadata(
            component_id="reg_lasso",
            display_name="Lasso Regressor",
            category=ComponentCategory.REGRESSION_ESTIMATOR,
            role=ComponentRole.ESTIMATOR,
            supported_tasks=_REGRESSION_TASKS,
            accepted_input_dtypes=("numeric_matrix",),
            output_representation="continuous_predictions",
            requires_no_missing=True,
            supports_random_state=True,
            parameters=(
                ParameterSpec(
                    name="alpha",
                    value_type=ParameterValueType.FLOAT,
                    default=1.0,
                    min_value=1e-4,
                    max_value=1e4,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.FLOAT_LOG_UNIFORM, low=1e-3, high=50.0
                    ),
                    description="L1 regularization strength",
                ),
                ParameterSpec(
                    name="fit_intercept",
                    value_type=ParameterValueType.BOOL,
                    default=True,
                    description="Calculate intercept",
                ),
                ParameterSpec(
                    name="max_iter",
                    value_type=ParameterValueType.INT,
                    default=2000,
                    min_value=100,
                    max_value=20_000,
                    description="Maximum coordinate descent iterations",
                ),
                ParameterSpec(
                    name="selection",
                    value_type=ParameterValueType.ENUM,
                    default="cyclic",
                    choices=("cyclic", "random"),
                    description="Coefficient update order",
                ),
            ),
            resource_notes="Sparse L1 regression; benefits from feature scaling.",
        ),
        ComponentMetadata(
            component_id="reg_decision_tree",
            display_name="Decision Tree Regressor",
            category=ComponentCategory.REGRESSION_ESTIMATOR,
            role=ComponentRole.ESTIMATOR,
            supported_tasks=_REGRESSION_TASKS,
            accepted_input_dtypes=("numeric_matrix",),
            output_representation="continuous_predictions",
            requires_no_missing=True,
            supports_random_state=True,
            parameters=(
                ParameterSpec(
                    name="criterion",
                    value_type=ParameterValueType.ENUM,
                    default="squared_error",
                    choices=("squared_error", "friedman_mse", "absolute_error", "poisson"),
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.CATEGORICAL,
                        choices=("squared_error", "friedman_mse", "absolute_error"),
                    ),
                    description="Split quality metric",
                ),
                ParameterSpec(
                    name="max_depth",
                    value_type=ParameterValueType.INT,
                    default=None,
                    nullable=True,
                    min_value=1,
                    max_value=64,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=2, high=30, step=1
                    ),
                    description="Maximum tree depth",
                ),
                ParameterSpec(
                    name="min_samples_split",
                    value_type=ParameterValueType.INT,
                    default=2,
                    min_value=2,
                    max_value=100,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=2, high=20, step=1
                    ),
                    description="Minimum samples to split",
                ),
                ParameterSpec(
                    name="min_samples_leaf",
                    value_type=ParameterValueType.INT,
                    default=1,
                    min_value=1,
                    max_value=100,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=1, high=20, step=1
                    ),
                    description="Minimum samples at a leaf",
                ),
            ),
            resource_notes="Fast single-tree regressor.",
        ),
        ComponentMetadata(
            component_id="reg_random_forest",
            display_name="Random Forest Regressor",
            category=ComponentCategory.REGRESSION_ESTIMATOR,
            role=ComponentRole.ESTIMATOR,
            supported_tasks=_REGRESSION_TASKS,
            accepted_input_dtypes=("numeric_matrix",),
            output_representation="continuous_predictions",
            requires_no_missing=True,
            supports_random_state=True,
            parameters=(
                ParameterSpec(
                    name="n_estimators",
                    value_type=ParameterValueType.INT,
                    default=100,
                    min_value=10,
                    max_value=500,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=50, high=300, step=25
                    ),
                    description="Number of trees",
                ),
                ParameterSpec(
                    name="max_depth",
                    value_type=ParameterValueType.INT,
                    default=None,
                    nullable=True,
                    min_value=1,
                    max_value=64,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=3, high=30, step=1
                    ),
                    description="Maximum depth of each tree",
                ),
                ParameterSpec(
                    name="min_samples_leaf",
                    value_type=ParameterValueType.INT,
                    default=1,
                    min_value=1,
                    max_value=100,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=1, high=15, step=1
                    ),
                    description="Minimum samples at a leaf",
                ),
                ParameterSpec(
                    name="max_features",
                    value_type=ParameterValueType.ENUM,
                    default="sqrt",
                    nullable=True,
                    choices=("sqrt", "log2"),
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.CATEGORICAL, choices=("sqrt", "log2")
                    ),
                    description="Features considered per split",
                ),
            ),
            resource_notes="Moderate CPU/RAM; strong non-linear regression baseline.",
        ),
        ComponentMetadata(
            component_id="reg_extra_trees",
            display_name="Extra Trees Regressor",
            category=ComponentCategory.REGRESSION_ESTIMATOR,
            role=ComponentRole.ESTIMATOR,
            supported_tasks=_REGRESSION_TASKS,
            accepted_input_dtypes=("numeric_matrix",),
            output_representation="continuous_predictions",
            requires_no_missing=True,
            supports_random_state=True,
            parameters=(
                ParameterSpec(
                    name="n_estimators",
                    value_type=ParameterValueType.INT,
                    default=100,
                    min_value=10,
                    max_value=500,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=50, high=300, step=25
                    ),
                    description="Number of randomized trees",
                ),
                ParameterSpec(
                    name="max_depth",
                    value_type=ParameterValueType.INT,
                    default=None,
                    nullable=True,
                    min_value=1,
                    max_value=64,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=3, high=30, step=1
                    ),
                    description="Maximum tree depth",
                ),
                ParameterSpec(
                    name="min_samples_leaf",
                    value_type=ParameterValueType.INT,
                    default=1,
                    min_value=1,
                    max_value=100,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=1, high=15, step=1
                    ),
                    description="Minimum samples at a leaf",
                ),
            ),
            resource_notes="Low variance randomized forest regressor.",
        ),
        ComponentMetadata(
            component_id="reg_knn",
            display_name="K-Nearest Neighbours Regressor",
            category=ComponentCategory.REGRESSION_ESTIMATOR,
            role=ComponentRole.ESTIMATOR,
            supported_tasks=_REGRESSION_TASKS,
            accepted_input_dtypes=("numeric_matrix",),
            output_representation="continuous_predictions",
            requires_no_missing=True,
            supports_random_state=False,
            parameters=(
                ParameterSpec(
                    name="n_neighbors",
                    value_type=ParameterValueType.INT,
                    default=5,
                    min_value=1,
                    max_value=100,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=1, high=35, step=2
                    ),
                    description="Number of nearest neighbors",
                ),
                ParameterSpec(
                    name="weights",
                    value_type=ParameterValueType.ENUM,
                    default="uniform",
                    choices=("uniform", "distance"),
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.CATEGORICAL, choices=("uniform", "distance")
                    ),
                    description="Neighbor weight function",
                ),
                ParameterSpec(
                    name="p",
                    value_type=ParameterValueType.INT,
                    default=2,
                    min_value=1,
                    max_value=5,
                    description="Minkowski distance power parameter",
                ),
            ),
            resource_notes="Sensitive to feature scale; best on small/medium datasets.",
        ),
        ComponentMetadata(
            component_id="reg_svr",
            display_name="Support Vector Regressor",
            category=ComponentCategory.REGRESSION_ESTIMATOR,
            role=ComponentRole.ESTIMATOR,
            supported_tasks=_REGRESSION_TASKS,
            accepted_input_dtypes=("numeric_matrix",),
            output_representation="continuous_predictions",
            requires_no_missing=True,
            supports_random_state=False,
            parameters=(
                ParameterSpec(
                    name="C",
                    value_type=ParameterValueType.FLOAT,
                    default=1.0,
                    min_value=1e-4,
                    max_value=1e4,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.FLOAT_LOG_UNIFORM, low=1e-2, high=100.0
                    ),
                    description="Regularization parameter",
                ),
                ParameterSpec(
                    name="kernel",
                    value_type=ParameterValueType.ENUM,
                    default="rbf",
                    choices=("linear", "poly", "rbf", "sigmoid"),
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.CATEGORICAL, choices=("linear", "rbf")
                    ),
                    description="Kernel type",
                ),
                ParameterSpec(
                    name="epsilon",
                    value_type=ParameterValueType.FLOAT,
                    default=0.1,
                    min_value=1e-4,
                    max_value=10.0,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.FLOAT_UNIFORM, low=0.01, high=0.5
                    ),
                    description="Epsilon-tube width",
                ),
                ParameterSpec(
                    name="gamma",
                    value_type=ParameterValueType.ENUM,
                    default="scale",
                    choices=("scale", "auto"),
                    description="Kernel coefficient mode",
                ),
            ),
            resource_notes="Scales super-linearly with rows; requires feature scaling.",
        ),
        ComponentMetadata(
            component_id="reg_hist_gradient_boosting",
            display_name="Histogram Gradient Boosting Regressor",
            category=ComponentCategory.REGRESSION_ESTIMATOR,
            role=ComponentRole.ESTIMATOR,
            supported_tasks=_REGRESSION_TASKS,
            accepted_input_dtypes=("dense_numeric",),
            output_representation="continuous_predictions",
            supports_missing_values=True,
            requires_no_missing=False,
            requires_dense_input=True,
            supports_sparse_input=False,
            supports_random_state=True,
            parameters=(
                ParameterSpec(
                    name="loss",
                    value_type=ParameterValueType.ENUM,
                    default="squared_error",
                    choices=("squared_error", "absolute_error", "poisson"),
                    description="Regression loss function",
                ),
                ParameterSpec(
                    name="learning_rate",
                    value_type=ParameterValueType.FLOAT,
                    default=0.1,
                    min_value=1e-3,
                    max_value=1.0,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.FLOAT_LOG_UNIFORM, low=1e-2, high=0.3
                    ),
                    description="Boosting learning rate",
                ),
                ParameterSpec(
                    name="max_iter",
                    value_type=ParameterValueType.INT,
                    default=100,
                    min_value=10,
                    max_value=500,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=50, high=300, step=25
                    ),
                    description="Maximum boosting iterations",
                ),
                ParameterSpec(
                    name="max_leaf_nodes",
                    value_type=ParameterValueType.INT,
                    default=31,
                    nullable=True,
                    min_value=2,
                    max_value=255,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=15, high=127, step=4
                    ),
                    description="Maximum leaves per tree",
                ),
                ParameterSpec(
                    name="max_depth",
                    value_type=ParameterValueType.INT,
                    default=None,
                    nullable=True,
                    min_value=1,
                    max_value=32,
                    description="Optional maximum tree depth",
                ),
                ParameterSpec(
                    name="min_samples_leaf",
                    value_type=ParameterValueType.INT,
                    default=20,
                    min_value=1,
                    max_value=200,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM, low=5, high=50, step=5
                    ),
                    description="Minimum samples per leaf",
                ),
                ParameterSpec(
                    name="l2_regularization",
                    value_type=ParameterValueType.FLOAT,
                    default=0.0,
                    min_value=0.0,
                    max_value=100.0,
                    tunable=True,
                    search_space=ParameterSearchSpace(
                        kind=SearchSpaceKind.FLOAT_UNIFORM, low=0.0, high=10.0
                    ),
                    description="L2 leaf regularization",
                ),
            ),
            resource_notes="Requires dense matrix; handles native NaNs on numerical columns.",
        ),
    )


class ComponentRegistry:
    """Curated, immutable, versioned registry of allowlisted P1 components."""

    def __init__(
        self,
        components: tuple[ComponentMetadata, ...] | None = None,
        *,
        registry_version: str = REGISTRY_VERSION,
        class_map: Mapping[str, type[Any]] | None = None,
    ) -> None:
        self._registry_version = registry_version
        catalog = components if components is not None else _build_default_catalog()
        seen: dict[str, ComponentMetadata] = {}
        for item in catalog:
            if item.component_id in seen:
                raise ValueError(f"Duplicate component_id in registry: '{item.component_id}'")
            seen[item.component_id] = item
        self._components = seen
        self._class_map = dict(class_map if class_map is not None else _COMPONENT_CLASSES)

    @property
    def registry_version(self) -> str:
        return self._registry_version

    def has(self, component_id: str) -> bool:
        return component_id in self._components

    def get(self, component_id: str) -> ComponentMetadata:
        if component_id not in self._components:
            raise PipelineError(
                make_pipeline_error(
                    PipelineErrorCode.UNKNOWN_COMPONENT,
                    f"Component '{component_id}' is not in the active allowlisted P1 registry",
                    category=ErrorCategory.VALIDATION,
                    producer="P1",
                    details={
                        "component_id": component_id,
                        "registry_version": self._registry_version,
                    },
                )
            )
        return self._components[component_id]

    def list_all(self) -> tuple[ComponentMetadata, ...]:
        return tuple(self._components.values())

    def list_by_role(self, role: ComponentRole) -> tuple[ComponentMetadata, ...]:
        return tuple(c for c in self._components.values() if c.role == role)

    def list_estimators(
        self, task_type: PipelineTaskType | None = None
    ) -> tuple[ComponentMetadata, ...]:
        ests = self.list_by_role(ComponentRole.ESTIMATOR)
        if task_type is None:
            return ests
        return tuple(c for c in ests if task_type in c.supported_tasks)

    def get_tunable_parameters(self, component_id: str) -> tuple[ParameterSpec, ...]:
        """Expose P1 tunable parameter metadata for M2 without owning HPO policy."""
        return self.get(component_id).tunable_parameters()

    def get_component_class(self, component_id: str) -> type[Any]:
        """Return the allowlisted scikit-learn class registered for component_id."""
        meta = self.get(component_id)
        cls = self._class_map.get(meta.component_id)
        if cls is None:
            raise PipelineError(
                make_pipeline_error(
                    PipelineErrorCode.DEPENDENCY_UNAVAILABLE,
                    f"Registered component '{component_id}' has no bound runtime implementation",
                    category=ErrorCategory.CONFIGURATION,
                    producer="P1",
                    details={"component_id": component_id},
                )
            )
        return cls

    def check_dependency_available(self, component_id: str) -> tuple[bool, str | None]:
        """Check whether the component's required dependency is installed (no auto-install)."""
        meta = self.get(component_id)
        try:
            installed = importlib_metadata.version(meta.required_dependency)
        except importlib_metadata.PackageNotFoundError:
            return False, None
        return self._version_at_least(installed, meta.min_dependency_version), installed

    def dependency_versions(self) -> dict[str, str]:
        """Return installed versions for dependencies referenced by the registry."""
        versions: dict[str, str] = {}
        for dep in sorted({c.required_dependency for c in self._components.values()}):
            try:
                versions[dep] = importlib_metadata.version(dep)
            except importlib_metadata.PackageNotFoundError:
                versions[dep] = "unavailable"
        for extra in ("numpy", "pandas"):
            try:
                versions[extra] = importlib_metadata.version(extra)
            except importlib_metadata.PackageNotFoundError:
                versions[extra] = "unavailable"
        return versions

    def resolve_effective_params(
        self,
        component_id: str,
        params: Mapping[str, Any],
        *,
        random_state: int | None = None,
    ) -> dict[str, Any]:
        """Merge fixed defaults, ParameterSpec defaults, caller params, and random_state."""
        meta = self.get(component_id)
        effective: dict[str, Any] = dict(meta.fixed_params)
        for pspec in meta.parameters:
            if not pspec.required:
                effective[pspec.name] = pspec.default
        for key, value in params.items():
            effective[key] = value
        if meta.supports_random_state and random_state is not None:
            effective["random_state"] = random_state
        return effective

    def create_component_instance(
        self,
        component_id: str,
        params: Mapping[str, Any],
        *,
        random_state: int | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Instantiate a fresh allowlisted component and return (instance, applied_params)."""
        cls = self.get_component_class(component_id)
        applied = self.resolve_effective_params(
            component_id,
            params,
            random_state=random_state,
        )
        ctor_kwargs = dict(applied)
        if component_id == "selector_select_k_best":
            score_name = str(ctor_kwargs.get("score_func", "f_classif"))
            if score_name not in _SCORE_FUNC_MAP:
                raise PipelineError(
                    make_pipeline_error(
                        PipelineErrorCode.INVALID_PARAMETER,
                        f"Unsupported SelectKBest score_func '{score_name}'",
                        category=ErrorCategory.VALIDATION,
                        producer="P1",
                        details={"component_id": component_id},
                    )
                )
            ctor_kwargs["score_func"] = _SCORE_FUNC_MAP[score_name]
        instance = cls(**ctor_kwargs)
        return instance, applied

    @staticmethod
    def _version_at_least(installed: str, minimum: str) -> bool:
        def _parse(ver: str) -> tuple[int, ...]:
            parts: list[int] = []
            for seg in ver.split("."):
                digits = "".join(ch for ch in seg if ch.isdigit())
                if digits:
                    parts.append(int(digits))
            return tuple(parts)

        inst_t = _parse(installed)
        min_t = _parse(minimum)
        length = max(len(inst_t), len(min_t))
        inst_pad = inst_t + (0,) * (length - len(inst_t))
        min_pad = min_t + (0,) * (length - len(min_t))
        return inst_pad >= min_pad


_DEFAULT_REGISTRY = ComponentRegistry()


def get_default_registry() -> ComponentRegistry:
    """Return the immutable default MVP P1 ComponentRegistry."""
    return _DEFAULT_REGISTRY
