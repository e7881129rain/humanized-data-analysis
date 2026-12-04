"""Part 4 共用特徵前處理：訓練 fold 內補值、類別 one-hot 與未知類別處理。"""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.base import BaseEstimator, TransformerMixin


MAX_DENSE_BYTES = 512 * 1024 * 1024


def _as_strings(values):
    return np.asarray(values).astype(str)


def _normalize_categories(values):
    normalized = np.empty(np.shape(values), dtype=object)
    for index, value in np.ndenumerate(np.asarray(values, dtype=object)):
        normalized[index] = np.nan if pd.isna(value) else str(value)
    return normalized


class SparseToDense(BaseEstimator, TransformerMixin):
    """供不支援 sparse input 的少數模型使用，並在轉換前限制記憶體用量。"""

    def fit(self, values, y=None):
        return self

    def transform(self, values):
        if not hasattr(values, "toarray"):
            return values
        required = values.shape[0] * values.shape[1] * max(values.dtype.itemsize, 8)
        if required > MAX_DENSE_BYTES:
            raise ValueError(
                "類別欄位展開後，這個模型需要超過 512 MiB 的暫存記憶體。"
                "請減少高基數類別欄位，或改用支援稀疏資料的模型。"
            )
        return values.toarray()


def build_feature_pipeline(model, numeric_columns, categorical_columns):
    """建立包含訓練內補值與 One-Hot 的模型 Pipeline。"""
    transformers = []
    if numeric_columns:
        transformers.append((
            "numeric",
            SimpleImputer(strategy="median", keep_empty_features=True),
            list(numeric_columns),
        ))
    if categorical_columns:
        category_pipeline = Pipeline([
            ("normalize", FunctionTransformer(_normalize_categories, feature_names_out="one-to-one")),
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("as_string", FunctionTransformer(_as_strings, feature_names_out="one-to-one")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ])
        transformers.append(("categorical", category_pipeline, list(categorical_columns)))

    preprocessor = ColumnTransformer(transformers, remainder="drop", sparse_threshold=1.0)
    steps = [("preprocess", preprocessor)]
    if model.__class__.__name__ in {"GaussianNB", "GradientBoostingClassifier", "GradientBoostingRegressor"}:
        steps.append(("dense", SparseToDense()))
    steps.append(("model", model))
    return Pipeline(steps)
