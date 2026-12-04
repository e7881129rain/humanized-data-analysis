"""
Part 3 模型比較的參數定義（分類與迴歸）。預設值以 part_3.py 的 MODEL_CATALOG 為準（即目前的預設行為）。
欄位說明：name、kind（int / float / log / choice / none_int）、min/max、choices、default、label。
注意：Part 3 的預設值與 Part 4 不同（例如隨機森林預設深度不限）。
"""

# ---- 共用參數片段 ----
_HIDDEN = {"name": "hidden_layer_sizes", "kind": "tuple", "default": (64, 32),
           "label": "隱藏層結構（用逗號分隔，例如 64,32 或 100）"}
_ACTIVATION = {"name": "activation", "kind": "choice", "choices": ["relu", "tanh", "logistic"],
               "default": "relu", "label": "隱藏層激勵函數"}
_SOLVER = {"name": "solver", "kind": "choice", "choices": ["adam", "sgd", "lbfgs"],
           "default": "adam", "label": "最佳化演算法（lbfgs 適合小資料）"}
_EARLY_STOP = {"name": "early_stopping", "kind": "choice", "choices": [True, False],
               "default": True, "label": "提前停止（驗證集不再進步就停）"}
_BATCH = {"name": "batch_size", "kind": "choice", "choices": ["auto", 32, 64, 128],
          "default": "auto", "label": "批次大小"}


def _dnn_params():
    return [
        _HIDDEN, _ACTIVATION, _SOLVER,
        {"name": "learning_rate_init", "kind": "log", "min": 1e-4, "max": 1e-2, "default": 1e-3,
         "label": "學習率（初始）"},
        {"name": "alpha", "kind": "log", "min": 1e-5, "max": 1e-1, "default": 1e-4,
         "label": "L2 正則化強度（越大越不易過擬合）"},
        _EARLY_STOP, _BATCH,
        {"name": "max_iter", "kind": "int", "min": 100, "max": 2000, "default": 500,
         "label": "最大迭代次數"},
    ]


def _forest_params(criterion_choices, bootstrap_default):
    return [
        {"name": "n_estimators", "kind": "int", "min": 50, "max": 500, "default": 200,
         "label": "樹的數量"},
        {"name": "criterion", "kind": "choice", "choices": criterion_choices,
         "default": criterion_choices[0], "label": "分割準則"},
        {"name": "max_depth", "kind": "none_int", "min": 1, "max": 20, "default": None,
         "label": "最大深度（None 表示不限）"},
        {"name": "min_samples_leaf", "kind": "int", "min": 1, "max": 50, "default": 1,
         "label": "葉節點最少樣本數"},
        {"name": "bootstrap", "kind": "choice", "choices": [True, False],
         "default": bootstrap_default, "label": "有放回抽樣（bootstrap）"},
    ]


_KNN_METRIC = {"name": "metric", "kind": "choice", "choices": ["minkowski", "manhattan"],
               "default": "minkowski", "label": "距離度量"}

_GB_PARAMS = [
    {"name": "n_estimators", "kind": "int", "min": 50, "max": 500, "default": 100,
     "label": "提升輪數"},
    {"name": "learning_rate", "kind": "float", "min": 0.01, "max": 0.5, "default": 0.1,
     "label": "學習率（越小越需要更多輪數）"},
    {"name": "max_depth", "kind": "int", "min": 1, "max": 10, "default": 3,
     "label": "每棵樹的最大深度"},
    {"name": "subsample", "kind": "float", "min": 0.5, "max": 1.0, "default": 1.0,
     "label": "每輪抽樣比例（<1 可降低過擬合）"},
]

_ADA_PARAMS = [
    {"name": "n_estimators", "kind": "int", "min": 10, "max": 300, "default": 200,
     "label": "弱學習器數量"},
    {"name": "learning_rate", "kind": "float", "min": 0.05, "max": 2.0, "default": 1.0,
     "label": "學習率"},
]

_SVM_KERNEL = {"name": "kernel", "kind": "choice", "choices": ["linear", "rbf", "poly"],
               "default": "rbf", "label": "核函數"}
_SVM_GAMMA = {"name": "gamma", "kind": "choice", "choices": ["scale", "auto"],
              "default": "scale", "label": "rbf / poly 核的 gamma 設定"}

PARAM_SCHEMA_PART3 = {
    "classification": {
        "邏輯迴歸": [
            {"name": "C", "kind": "log", "min": 0.01, "max": 100.0, "default": 1.0,
             "label": "正則化強度的倒數（越小越強）"},
            {"name": "max_iter", "kind": "int", "min": 100, "max": 5000, "default": 1000,
             "label": "最大迭代次數"},
        ],
        "SVC": [
            {"name": "C", "kind": "log", "min": 0.01, "max": 100.0, "default": 1.0,
             "label": "懲罰係數（越大越貼近訓練資料）"},
            _SVM_KERNEL, _SVM_GAMMA,
        ],
        "Naive Bayes（Gaussian）": [
            {"name": "var_smoothing", "kind": "log", "min": 1e-12, "max": 1e-2, "default": 1e-9,
             "label": "變異數平滑量（數值穩定用）"},
        ],
        "Naive Bayes（Multinomial）": [
            {"name": "alpha", "kind": "log", "min": 0.01, "max": 10.0, "default": 1.0,
             "label": "平滑係數（拉普拉斯平滑）"},
        ],
        "Naive Bayes（Categorical）": [
            {"name": "alpha", "kind": "log", "min": 0.01, "max": 10.0, "default": 1.0,
             "label": "平滑係數（拉普拉斯平滑）"},
        ],
        "隨機森林（分類）": _forest_params(["gini", "entropy"], True) + [
            {"name": "max_features", "kind": "choice", "choices": ["sqrt", "log2", None],
             "default": "sqrt", "label": "每次分裂考慮的特徵數"},
        ],
        "KNN（分類）": [
            {"name": "n_neighbors", "kind": "int", "min": 1, "max": 50, "default": 5,
             "label": "鄰居數 k（建議取奇數）"},
            {"name": "weights", "kind": "choice", "choices": ["uniform", "distance"],
             "default": "uniform", "label": "投票權重"},
            _KNN_METRIC,
        ],
        "Extra Trees（分類）": _forest_params(["gini", "entropy"], False) + [
            {"name": "max_features", "kind": "choice", "choices": ["sqrt", "log2", None],
             "default": "sqrt", "label": "每次分裂考慮的特徵數"},
        ],
        "AdaBoost（分類）": list(_ADA_PARAMS),
        "Gradient Boosting（分類）": list(_GB_PARAMS),
        "DNN（分類，MLP）": _dnn_params(),
    },
    "regression": {
        "線性迴歸": [],
        "SVR": [
            {"name": "C", "kind": "log", "min": 0.01, "max": 100.0, "default": 1.0,
             "label": "懲罰係數（越大越貼近訓練資料）"},
            _SVM_KERNEL, _SVM_GAMMA,
            {"name": "epsilon", "kind": "float", "min": 0.01, "max": 0.5, "default": 0.1,
             "label": "ε 管道寬度（越窄越貼近資料）"},
        ],
        "隨機森林（迴歸）": _forest_params(["squared_error", "absolute_error"], True),
        "KNN（迴歸）": [
            {"name": "n_neighbors", "kind": "int", "min": 1, "max": 50, "default": 5,
             "label": "鄰居數 k（建議取奇數）"},
            {"name": "weights", "kind": "choice", "choices": ["uniform", "distance"],
             "default": "uniform", "label": "平均權重"},
            _KNN_METRIC,
        ],
        "Extra Trees（迴歸）": _forest_params(["squared_error", "absolute_error"], False),
        "AdaBoost（迴歸）": list(_ADA_PARAMS),
        "Gradient Boosting（迴歸）": list(_GB_PARAMS),
        "DNN（迴歸，MLP）": _dnn_params(),
    },
}


# Part 5 決策樹（深度由驗證集自動選定，不在此設定）。default 與 part_5.make_tree 的 sklearn 預設一致。
PARAM_SCHEMA_PART5 = {
    "classification": [
        {"name": "criterion", "kind": "choice", "choices": ["gini", "entropy"],
         "default": "gini", "label": "分裂準則（gini 為 CART 預設；entropy 為資訊增益）"},
        {"name": "min_samples_split", "kind": "int", "min": 2, "max": 100, "default": 2,
         "label": "分裂所需最少樣本數"},
        {"name": "min_samples_leaf", "kind": "int", "min": 1, "max": 100, "default": 1,
         "label": "葉節點最少樣本數（越大越平滑）"},
        {"name": "ccp_alpha", "kind": "float", "min": 0.0, "max": 0.1, "default": 0.0,
         "label": "後置修剪強度（0 表示不修剪）"},
    ],
    "regression": [
        {"name": "criterion", "kind": "choice", "choices": ["squared_error", "absolute_error"],
         "default": "squared_error", "label": "分裂準則"},
        {"name": "min_samples_split", "kind": "int", "min": 2, "max": 100, "default": 2,
         "label": "分裂所需最少樣本數"},
        {"name": "min_samples_leaf", "kind": "int", "min": 1, "max": 100, "default": 1,
         "label": "葉節點最少樣本數（越大越平滑）"},
        {"name": "ccp_alpha", "kind": "float", "min": 0.0, "max": 0.1, "default": 0.0,
         "label": "後置修剪強度（0 表示不修剪）"},
    ],
}


# XGBoost / LightGBM（需安裝套件才會出現；參數名稱為 sklearn 介面的正式名稱）。
# default 與 part_3.py 的 MODEL_CATALOG 一致（n_estimators=200）。
_XGB_LGBM_PARAMS = {
    "XGBoost": [
        {"name": "n_estimators", "kind": "int", "min": 50, "max": 1000, "default": 200,
         "label": "提升輪數（樹的數量）"},
        {"name": "learning_rate", "kind": "float", "min": 0.01, "max": 0.5, "default": 0.3,
         "label": "學習率（越小越需要更多輪數）"},
        {"name": "max_depth", "kind": "int", "min": 1, "max": 12, "default": 6,
         "label": "每棵樹的最大深度"},
        {"name": "subsample", "kind": "float", "min": 0.5, "max": 1.0, "default": 1.0,
         "label": "每輪抽樣比例（<1 可降低過擬合）"},
        {"name": "colsample_bytree", "kind": "float", "min": 0.5, "max": 1.0, "default": 1.0,
         "label": "每棵樹抽樣的特徵比例"},
        {"name": "reg_alpha", "kind": "float", "min": 0.0, "max": 10.0, "default": 0.0,
         "label": "L1 正則化強度"},
        {"name": "reg_lambda", "kind": "float", "min": 0.0, "max": 10.0, "default": 1.0,
         "label": "L2 正則化強度"},
    ],
    "LightGBM": [
        {"name": "n_estimators", "kind": "int", "min": 50, "max": 1000, "default": 200,
         "label": "提升輪數（樹的數量）"},
        {"name": "learning_rate", "kind": "float", "min": 0.01, "max": 0.5, "default": 0.1,
         "label": "學習率（越小越需要更多輪數）"},
        {"name": "num_leaves", "kind": "int", "min": 4, "max": 256, "default": 31,
         "label": "葉節點數量（越大越複雜，易過擬合）"},
        {"name": "colsample_bytree", "kind": "float", "min": 0.5, "max": 1.0, "default": 1.0,
         "label": "每棵樹抽樣的特徵比例"},
        {"name": "reg_lambda", "kind": "float", "min": 0.0, "max": 10.0, "default": 0.0,
         "label": "L2 正則化強度"},
    ],
}

PARAM_SCHEMA_PART3["classification"].update({
    "XGBoost（分類）": _XGB_LGBM_PARAMS["XGBoost"],
    "LightGBM（分類）": _XGB_LGBM_PARAMS["LightGBM"],
})
PARAM_SCHEMA_PART3["regression"].update({
    "XGBoost（迴歸）": _XGB_LGBM_PARAMS["XGBoost"],
    "LightGBM（迴歸）": _XGB_LGBM_PARAMS["LightGBM"],
})


# 新增的決策樹、Ridge、Lasso（預設值與 part_3.py 的 MODEL_CATALOG 一致）
_TREE_PARAMS_CLF = [
    {"name": "criterion", "kind": "choice", "choices": ["gini", "entropy"],
     "default": "gini", "label": "分裂準則"},
    {"name": "max_depth", "kind": "none_int", "min": 1, "max": 20, "default": 5,
     "label": "最大深度（None 表示不限）"},
    {"name": "min_samples_leaf", "kind": "int", "min": 1, "max": 100, "default": 1,
     "label": "葉節點最少樣本數（越大越平滑）"},
]
_TREE_PARAMS_REG = [
    {"name": "criterion", "kind": "choice", "choices": ["squared_error", "absolute_error"],
     "default": "squared_error", "label": "分裂準則"},
    {"name": "max_depth", "kind": "none_int", "min": 1, "max": 20, "default": 5,
     "label": "最大深度（None 表示不限）"},
    {"name": "min_samples_leaf", "kind": "int", "min": 1, "max": 100, "default": 1,
     "label": "葉節點最少樣本數（越大越平滑）"},
]
PARAM_SCHEMA_PART3["classification"]["決策樹（分類）"] = _TREE_PARAMS_CLF
PARAM_SCHEMA_PART3["regression"]["決策樹（迴歸）"] = _TREE_PARAMS_REG
PARAM_SCHEMA_PART3["regression"]["Ridge（迴歸）"] = [
    {"name": "alpha", "kind": "log", "min": 1e-3, "max": 100.0, "default": 1.0,
     "label": "正則化強度 alpha（越大係數越小）"},
    {"name": "solver", "kind": "choice", "choices": ["auto", "svd", "cholesky", "lsqr"],
     "default": "auto", "label": "求解方法（一般保持 auto）"},
]
PARAM_SCHEMA_PART3["regression"]["Lasso（迴歸）"] = [
    {"name": "alpha", "kind": "log", "min": 1e-4, "max": 10.0, "default": 1.0,
     "label": "正則化強度 alpha（越大越多係數變 0）"},
    {"name": "max_iter", "kind": "int", "min": 1000, "max": 100000, "default": 10000,
     "label": "最大迭代次數（不收斂時再加大）"},
    {"name": "selection", "kind": "choice", "choices": ["cyclic", "random"],
     "default": "cyclic", "label": "座標下降的更新順序"},
]
