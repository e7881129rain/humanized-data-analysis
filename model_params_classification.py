"""
Part 4 分類模型的參數定義（供 Streamlit 產生參數欄位）。
default 必須與 part_4_classification.make_catalog() 的預設一致；使用者未改動的參數不會送出覆寫。
欄位：name、kind（int / float / log / choice / none_int）、min/max、choices、default、label。
"""

_MLP_HIDDEN = {"name": "hidden_layer_sizes", "kind": "tuple", "default": (100,),
               "label": "隱藏層結構（用逗號分隔，例如 100 或 64,32）"}
_MLP_ACT = {"name": "activation", "kind": "choice", "choices": ["relu", "tanh", "logistic"],
            "default": "relu", "label": "隱藏層激勵函數"}
_MLP_SOLVER = {"name": "solver", "kind": "choice", "choices": ["adam", "sgd", "lbfgs"],
               "default": "adam", "label": "最佳化演算法（lbfgs 適合小資料）"}
_MLP_EARLY = {"name": "early_stopping", "kind": "choice", "choices": [True, False],
              "default": False, "label": "提前停止（驗證集不再進步就停）"}
_MLP_BATCH = {"name": "batch_size", "kind": "choice", "choices": ["auto", 32, 64, 128],
              "default": "auto", "label": "批次大小"}
_BOOT_TRUE = {"name": "bootstrap", "kind": "choice", "choices": [True, False],
              "default": True, "label": "有放回抽樣（bootstrap）"}
_BOOT_FALSE = {"name": "bootstrap", "kind": "choice", "choices": [True, False],
               "default": False, "label": "有放回抽樣（bootstrap）"}
_KNN_METRIC = {"name": "metric", "kind": "choice", "choices": ["minkowski", "manhattan"],
               "default": "minkowski", "label": "距離度量"}
_SVM_KERNEL = {"name": "kernel", "kind": "choice", "choices": ["linear", "rbf", "poly"],
               "default": "rbf", "label": "核函數"}
_SVM_GAMMA = {"name": "gamma", "kind": "choice", "choices": ["scale", "auto"],
              "default": "scale", "label": "rbf / poly 核的 gamma 設定"}

PARAM_SCHEMA_CLASSIFICATION = {
    "DNN (MLP)": [
        _MLP_HIDDEN, _MLP_ACT, _MLP_SOLVER,
        {"name": "learning_rate_init", "kind": "log", "min": 1e-4, "max": 1e-2, "default": 1e-3,
         "label": "學習率（初始）"},
        {"name": "alpha", "kind": "log", "min": 1e-5, "max": 1e-1, "default": 1e-4,
         "label": "L2 正則化強度（越大越不易過擬合）"},
        _MLP_EARLY, _MLP_BATCH,
        {"name": "max_iter", "kind": "int", "min": 100, "max": 2000, "default": 500,
         "label": "最大迭代次數"},
    ],
    "Decision Tree (entropy)": [
        {"name": "criterion", "kind": "choice", "choices": ["gini", "entropy"],
         "default": "entropy", "label": "分裂準則"},
        {"name": "max_depth", "kind": "none_int", "min": 1, "max": 20, "default": 5,
         "label": "最大深度（None 表示不限）"},
        {"name": "min_samples_split", "kind": "int", "min": 2, "max": 100, "default": 2,
         "label": "分裂所需最少樣本數"},
        {"name": "min_samples_leaf", "kind": "int", "min": 1, "max": 100, "default": 1,
         "label": "葉節點最少樣本數（越大越平滑）"},
        {"name": "ccp_alpha", "kind": "float", "min": 0.0, "max": 0.1, "default": 0.0,
         "label": "後置修剪強度（0 表示不修剪）"},
    ],
    "Random Forest": [
        {"name": "n_estimators", "kind": "int", "min": 50, "max": 500, "default": 200,
         "label": "樹的數量"},
        {"name": "criterion", "kind": "choice", "choices": ["gini", "entropy"],
         "default": "entropy", "label": "分裂準則"},
        {"name": "max_depth", "kind": "none_int", "min": 1, "max": 20, "default": 5,
         "label": "最大深度（None 表示不限）"},
        {"name": "min_samples_leaf", "kind": "int", "min": 1, "max": 50, "default": 1,
         "label": "葉節點最少樣本數"},
        {"name": "max_features", "kind": "choice", "choices": ["sqrt", "log2", None],
         "default": "sqrt", "label": "每次分裂考慮的特徵數"},
        _BOOT_TRUE,
    ],
    "ExtraTrees": [
        {"name": "n_estimators", "kind": "int", "min": 50, "max": 500, "default": 200,
         "label": "樹的數量"},
        {"name": "criterion", "kind": "choice", "choices": ["gini", "entropy"],
         "default": "entropy", "label": "分裂準則"},
        {"name": "max_depth", "kind": "none_int", "min": 1, "max": 20, "default": 4,
         "label": "最大深度（None 表示不限）"},
        {"name": "min_samples_leaf", "kind": "int", "min": 1, "max": 50, "default": 1,
         "label": "葉節點最少樣本數"},
        {"name": "max_features", "kind": "choice", "choices": ["sqrt", "log2", None],
         "default": "log2", "label": "每次分裂考慮的特徵數"},
        _BOOT_FALSE,
    ],
    "AdaBoost": [
        {"name": "n_estimators", "kind": "int", "min": 10, "max": 300, "default": 50,
         "label": "弱學習器數量"},
        {"name": "learning_rate", "kind": "float", "min": 0.05, "max": 2.0, "default": 1.0,
         "label": "學習率"},
    ],
    "Gradient Boosting (GBDT)": [
        {"name": "n_estimators", "kind": "int", "min": 50, "max": 500, "default": 100,
         "label": "提升輪數"},
        {"name": "learning_rate", "kind": "float", "min": 0.01, "max": 0.5, "default": 0.1,
         "label": "學習率（越小越需要更多輪數）"},
        {"name": "max_depth", "kind": "int", "min": 1, "max": 10, "default": 3,
         "label": "每棵樹的最大深度"},
        {"name": "subsample", "kind": "float", "min": 0.5, "max": 1.0, "default": 1.0,
         "label": "每輪抽樣比例（<1 可降低過擬合）"},
    ],
    "Logistic Regression": [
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
    "KNN": [
        {"name": "n_neighbors", "kind": "int", "min": 1, "max": 50, "default": 5,
         "label": "鄰居數 k（建議取奇數）"},
        {"name": "weights", "kind": "choice", "choices": ["uniform", "distance"],
         "default": "uniform", "label": "投票權重"},
        _KNN_METRIC,
    ],
    "Gaussian Naive Bayes": [
        {"name": "var_smoothing", "kind": "log", "min": 1e-12, "max": 1e-2, "default": 1e-9,
         "label": "變異數平滑量（數值穩定用）"},
    ],
}


# ---- 補充：XGBoost／LightGBM／CatBoost（需安裝套件才會執行；預設值與 part_4_classification.make_catalog() 一致）----
PARAM_SCHEMA_CLASSIFICATION.update({
    "XGBoost": [
        {"name": "n_estimators", "kind": "int", "min": 50, "max": 1000, "default": 100,
         "label": "提升輪數（樹的數量）"},
        {"name": "learning_rate", "kind": "float", "min": 0.01, "max": 0.5, "default": 0.3,
         "label": "學習率（越小越需要更多輪數）"},
        {"name": "max_depth", "kind": "int", "min": 1, "max": 12, "default": 6,
         "label": "每棵樹的最大深度"},
        {"name": "min_child_weight", "kind": "int", "min": 1, "max": 20, "default": 1,
         "label": "子節點最小權重總和（越大越保守）"},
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
        {"name": "n_estimators", "kind": "int", "min": 50, "max": 1000, "default": 300,
         "label": "提升輪數（樹的數量）"},
        {"name": "learning_rate", "kind": "float", "min": 0.01, "max": 0.5, "default": 0.1,
         "label": "學習率（越小越需要更多輪數）"},
        {"name": "num_leaves", "kind": "int", "min": 4, "max": 256, "default": 30,
         "label": "葉節點數量（越大越複雜，易過擬合）"},
        {"name": "min_child_samples", "kind": "int", "min": 5, "max": 500, "default": 200,
         "label": "葉節點最少樣本數（越大越保守）"},
        {"name": "subsample", "kind": "float", "min": 0.5, "max": 1.0, "default": 1.0,
         "label": "每輪抽樣比例（<1 可降低過擬合）"},
        {"name": "colsample_bytree", "kind": "float", "min": 0.5, "max": 1.0, "default": 1.0,
         "label": "每棵樹抽樣的特徵比例"},
    ],
    "CatBoost": [
        {"name": "iterations", "kind": "int", "min": 50, "max": 1000, "default": 300,
         "label": "提升輪數"},
        {"name": "learning_rate", "kind": "float", "min": 0.01, "max": 0.5, "default": 0.05,
         "label": "學習率"},
        {"name": "depth", "kind": "int", "min": 2, "max": 10, "default": 4,
         "label": "對稱樹深度"},
        {"name": "l2_leaf_reg", "kind": "float", "min": 1.0, "max": 20.0, "default": 10.0,
         "label": "L2 正則化強度"},
    ],
})
