"""
Part 3 — Model Comparison
用途：依使用者選擇的任務、模型與切分方式，進行交叉驗證比較，
      輸出精簡比較表、過擬合提示、排名與長條圖。

設計原則
1. 直接讀取原始資料，不依賴 Part 1、Part 2 的輸出檔。
2. 使用 input() 互動選擇任務、Target、ID、Leakage 欄位、模型與切分方式。
3. 分群任務的 Target 必須為類別欄位，僅用於外部驗證 ARI、NMI（教材未提及，僅供參考）。
4. random_state 固定為 42；切分方式固定（教師設定 CV_FOLDS）。
5. 隨機切分：分類用 StratifiedKFold，迴歸用 KFold；時間切分：TimeSeriesSplit。
6. 圖表標籤使用英文。
7. 迴歸通過率依教材第二部分：誤差百分比 ≤ 25% 的筆數比例，需達 75% 以上。
8. DBSCAN 參數：先以 K-distance 圖決定 eps，再執行。
9. 時間切分會排除時間欄位無法解析的列，並於報告中列出筆數與範例。
10. 模型清單依講義新增 KNN、Extra Trees、AdaBoost、Gradient Boosting、DNN（以 sklearn MLP 實作）；
    K-Means 群數可由 Elbow Method 與側影值輔助判斷；二元分類輸出型一、型二誤差。

需與 common.py 放在同一資料夾。

必要套件：
    python -m pip install pandas numpy matplotlib scikit-learn openpyxl
    python -m pip install xgboost lightgbm   # 若要比較 XGBoost、LightGBM
    python -m pip install pyarrow            # 若要讀取 Parquet 檔案
"""

import progress
from pathlib import Path
from datetime import datetime
import glob
import json
import sys
import unicodedata
import warnings

import numpy as np
import pandas as pd
from common import suggest_excluded_columns, text_columns_to_review, ask_multi_choice_default

from common import (
    load_state, save_state, record_step, step_gate, choose_input, dataset_stem,
    output_dir as make_output_dir,
    saved_setup, save_setup, ask_reuse_setup,
    PASS_ERROR_THRESHOLD,
    PASS_RATE_REQUIRED,
    ReportWriter,
    load_data,
    format_table,
    section,
    is_datetime_like,
    ask_choice,
    ask_multi_choice,
    ask_multi_choice_index,
    ask_positive_number,
)
import matplotlib
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVR, SVC
from sklearn.naive_bayes import GaussianNB, MultinomialNB, CategoricalNB
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    ExtraTreesRegressor, ExtraTreesClassifier,
    AdaBoostRegressor, AdaBoostClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier,
)
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors, KNeighborsRegressor, KNeighborsClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    silhouette_score, adjusted_rand_score, normalized_mutual_info_score,
)
from sklearn.base import clone
from model_preprocessing import build_preprocessor as shared_build_preprocessor
from sklearn.metrics import confusion_matrix
from sklearn.neural_network import MLPRegressor, MLPClassifier

# 選用套件：載入失敗（未安裝，或 Mac 缺少 libomp 等原生函式庫）時只跳過該模型，不中止程式。
# 注意：XGBoost 的載入錯誤不是 ImportError，因此這裡攔截所有例外。
try:
    from xgboost import XGBRegressor, XGBClassifier
    HAS_XGB = True
    XGB_ERROR = ""
except Exception as error:
    HAS_XGB = False
    XGB_ERROR = f"{type(error).__name__}"

try:
    from lightgbm import LGBMRegressor, LGBMClassifier
    HAS_LGBM = True
    LGBM_ERROR = ""
except Exception as error:
    HAS_LGBM = False
    LGBM_ERROR = f"{type(error).__name__}"

matplotlib.rcParams["axes.unicode_minus"] = False


# ============================================================
# 0. 使用者設定（教師可調整）
# ============================================================

# 輸入檔由流程選擇（common.choose_input），輸出位置為 outputs/<資料名>/part_3/
STEP_NAME = "part_3"
REPORT_FILENAME = "Model_Comparison_Report.txt"
COMPARISON_CSV_FILENAME = "model_comparison_table.csv"
RMSE_BARPLOT_FILENAME = "model_rmse_barplot.png"
F1_BARPLOT_FILENAME = "model_f1_barplot.png"
PASSRATE_BARPLOT_FILENAME = "model_passrate_barplot.png"
CLUSTER_BARPLOT_FILENAME = "model_clustering_barplot.png"
KDIST_PLOT_FILENAME = "model_kdistance_plot.png"
ELBOW_PLOT_FILENAME = "model_elbow_plot.png"

RANDOM_STATE = 42
CV_FOLDS = 5
DEFAULT_N_CLUSTERS = 3

# 迴歸通過率門檻於 common.py 統一定義

# ============================================================
# 過擬合提示門檻（經驗值）
# ------------------------------------------------------------
# 目前設定：迴歸 RMSE 測試比訓練高出 20% 以上，視為過擬合風險高。
# 註記：
#   1. 此數值為暫定經驗值，非教材與文獻標準。
#   2. 教材（機器學習-2026.txt）僅以定性描述過擬合（訓練很準、測試不準、差距大），
#      未提供百分比門檻。
#   3. 待確認：之後若找到依據或由教師決定，請手動修改下方數值與註解。
# ============================================================
OVERFIT_GAP_THRESHOLD = {
    "RMSE_ratio": 0.20,
}

# DBSCAN 執行期參數（由 ask_clustering_params 設定）
DBSCAN_RUNTIME = {"eps": 0.5, "min_samples": 5}
KMEANS_RUNTIME = {"n_clusters": DEFAULT_N_CLUSTERS}
HIERARCHICAL_RUNTIME = {"n_clusters": DEFAULT_N_CLUSTERS}


# ============================================================
# 1. 模型目錄
# ============================================================

def _unavailable_reason(name):
    if name.startswith("XGBoost"):
        return f"XGBoost 載入失敗：{XGB_ERROR}" if XGB_ERROR else "未安裝 xgboost"
    if name.startswith("LightGBM"):
        return f"LightGBM 載入失敗：{LGBM_ERROR}" if LGBM_ERROR else "未安裝 lightgbm"
    return "未安裝對應套件"


def _always_available():
    return True


MODEL_CATALOG = {
    "regression": {
        "線性迴歸": {"build": lambda: LinearRegression(),
                     "available": _always_available, "scale": True},
        "Ridge（迴歸）": {"build": lambda: Ridge(alpha=1.0, random_state=RANDOM_STATE),
                       "available": _always_available, "scale": True},
        "Lasso（迴歸）": {"build": lambda: Lasso(alpha=1.0, max_iter=10000, random_state=RANDOM_STATE),
                       "available": _always_available, "scale": True},
        "決策樹（迴歸）": {"build": lambda: DecisionTreeRegressor(max_depth=5, random_state=RANDOM_STATE),
                      "available": _always_available, "scale": False},
        "SVR": {"build": lambda: SVR(),
                "available": _always_available, "scale": True},
        "隨機森林（迴歸）": {
            "build": lambda: RandomForestRegressor(
                n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
            "available": _always_available, "scale": False},
        "XGBoost（迴歸）": {
            "build": lambda: XGBRegressor(
                n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
            "available": lambda: HAS_XGB, "scale": False},
        "LightGBM（迴歸）": {
            "build": lambda: LGBMRegressor(
                n_estimators=200, random_state=RANDOM_STATE, verbose=-1),
            "available": lambda: HAS_LGBM, "scale": False},
    },
    "classification": {
        "邏輯迴歸": {"build": lambda: LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                     "available": _always_available, "scale": True},
        "決策樹（分類）": {"build": lambda: DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
                      "available": _always_available, "scale": False},
        "SVC": {"build": lambda: SVC(probability=True, random_state=RANDOM_STATE),
                "available": _always_available, "scale": True},
        "Naive Bayes（Gaussian）": {"build": lambda: GaussianNB(),
                                    "available": _always_available, "scale": False},
        "Naive Bayes（Multinomial）": {"build": lambda: MultinomialNB(),
                                       "available": _always_available, "scale": False},
        "Naive Bayes（Categorical）": {"build": lambda: CategoricalNB(min_categories=None),
                                       "available": _always_available, "scale": False},
        "隨機森林（分類）": {
            "build": lambda: RandomForestClassifier(
                n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
            "available": _always_available, "scale": False},
        "XGBoost（分類）": {
            "build": lambda: XGBClassifier(
                n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1,
                eval_metric="logloss"),
            "available": lambda: HAS_XGB, "scale": False},
        "LightGBM（分類）": {
            "build": lambda: LGBMClassifier(
                n_estimators=200, random_state=RANDOM_STATE, verbose=-1),
            "available": lambda: HAS_LGBM, "scale": False},
    },
    "clustering": {
        "K-Means": {"build": lambda: KMeans(n_clusters=KMEANS_RUNTIME["n_clusters"], n_init=10,
                                            random_state=RANDOM_STATE),
                    "available": _always_available, "scale": True},
        "階層式分群": {"build": lambda: AgglomerativeClustering(n_clusters=HIERARCHICAL_RUNTIME["n_clusters"]),
                      "available": _always_available, "scale": True},
        "DBSCAN": {"build": lambda: DBSCAN(eps=DBSCAN_RUNTIME["eps"],
                                           min_samples=DBSCAN_RUNTIME["min_samples"]),
                   "available": _always_available, "scale": True},
    },
}

MODEL_EN_NAME = {
    "線性迴歸": "Linear Regression",
    "Ridge（迴歸）": "Ridge (Reg)",
    "Lasso（迴歸）": "Lasso (Reg)",
    "決策樹（迴歸）": "Decision Tree (Reg)",
    "決策樹（分類）": "Decision Tree (Clf)",
    "SVR": "SVR",
    "隨機森林（迴歸）": "Random Forest (Reg)",
    "XGBoost（迴歸）": "XGBoost (Reg)",
    "LightGBM（迴歸）": "LightGBM (Reg)",
    "邏輯迴歸": "Logistic Regression",
    "SVC": "SVC",
    "Naive Bayes（Gaussian）": "Naive Bayes (Gaussian)",
    "Naive Bayes（Multinomial）": "Naive Bayes (Multinomial)",
    "Naive Bayes（Categorical）": "Naive Bayes (Categorical)",
    "隨機森林（分類）": "Random Forest (Clf)",
    "XGBoost（分類）": "XGBoost (Clf)",
    "LightGBM（分類）": "LightGBM (Clf)",
    "K-Means": "K-Means",
    "階層式分群": "Hierarchical Clustering",
    "DBSCAN": "DBSCAN",
}

# ---- 講義補充模型（依講義第一至四部分）----
MODEL_CATALOG["regression"].update({
    "KNN（迴歸）": {"build": lambda: KNeighborsRegressor(n_neighbors=5),
                  "available": _always_available, "scale": True},
    "Extra Trees（迴歸）": {"build": lambda: ExtraTreesRegressor(
                  n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
                  "available": _always_available, "scale": False},
    "AdaBoost（迴歸）": {"build": lambda: AdaBoostRegressor(
                  n_estimators=200, random_state=RANDOM_STATE),
                  "available": _always_available, "scale": False},
    "Gradient Boosting（迴歸）": {"build": lambda: GradientBoostingRegressor(
                  random_state=RANDOM_STATE),
                  "available": _always_available, "scale": False},
    "DNN（迴歸，MLP）": {"build": lambda: MLPRegressor(
                  hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True,
                  random_state=RANDOM_STATE),
                  "available": _always_available, "scale": True},
})
MODEL_CATALOG["classification"].update({
    "KNN（分類）": {"build": lambda: KNeighborsClassifier(n_neighbors=5),
                  "available": _always_available, "scale": True},
    "Extra Trees（分類）": {"build": lambda: ExtraTreesClassifier(
                  n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
                  "available": _always_available, "scale": False},
    "AdaBoost（分類）": {"build": lambda: AdaBoostClassifier(
                  n_estimators=200, random_state=RANDOM_STATE),
                  "available": _always_available, "scale": False},
    "Gradient Boosting（分類）": {"build": lambda: GradientBoostingClassifier(
                  random_state=RANDOM_STATE),
                  "available": _always_available, "scale": False},
    "DNN（分類，MLP）": {"build": lambda: MLPClassifier(
                  hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True,
                  random_state=RANDOM_STATE),
                  "available": _always_available, "scale": True},
})
MODEL_EN_NAME.update({
    "KNN（迴歸）": "KNN (Reg)",
    "Extra Trees（迴歸）": "Extra Trees (Reg)",
    "AdaBoost（迴歸）": "AdaBoost (Reg)",
    "Gradient Boosting（迴歸）": "Gradient Boosting (Reg)",
    "DNN（迴歸，MLP）": "DNN (MLP, Reg)",
    "KNN（分類）": "KNN (Clf)",
    "Extra Trees（分類）": "Extra Trees (Clf)",
    "AdaBoost（分類）": "AdaBoost (Clf)",
    "Gradient Boosting（分類）": "Gradient Boosting (Clf)",
    "DNN（分類，MLP）": "DNN (MLP, Clf)",
})

# 模型說明（講義來源）：只顯示於模型選單，不影響計算
MODEL_NOTE = {
    "線性迴歸": "Y 為數值；X 需數值化並標準化；基準模型（講義一）",
    "Ridge（迴歸）": "線性迴歸加 L2 正則化，係數變小但不為 0；需標準化（講義一）",
    "Lasso（迴歸）": "線性迴歸加 L1 正則化，部分係數會變成 0，可看出被留下的特徵；需標準化（講義一）",
    "決策樹（迴歸）": "以規則分割資料，可解讀；深度預設 5 以避免過擬合（講義三）",
    "決策樹（分類）": "以規則分割資料，可解讀；深度預設 5 以避免過擬合（講義三）",
    "SVR": "SVM 處理數值 Y；需標準化（講義一、三）",
    "隨機森林（迴歸）": "Bagging＋Tree，多棵樹投票（講義三）",
    "XGBoost（迴歸）": "Boosting，二階梯度修正殘差（講義三）",
    "LightGBM（迴歸）": "Boosting，依最大誤差葉節點建樹（講義三）",
    "KNN（迴歸）": "取最近 K 筆平均；需標準化（講義一）",
    "Extra Trees（迴歸）": "Bagging 變形，分裂點隨機選取（講義三）",
    "AdaBoost（迴歸）": "Boosting，提高錯分樣本權重（講義三）",
    "Gradient Boosting（迴歸）": "Boosting，依殘差修正（講義三）",
    "DNN（迴歸，MLP）": "多層神經網路，以 sklearn MLP 實作；需標準化（講義二）",
    "邏輯迴歸": "Y 為類別；X 需數值化並標準化（講義一）",
    "SVC": "SVM 處理類別 Y；需標準化（講義一、三）",
    "Naive Bayes（Gaussian）": "X 為數值，假設特徵獨立（講義一）",
    "Naive Bayes（Multinomial）": "X 為計數或類別特徵（講義一）",
    "Naive Bayes（Categorical）": "X 為類別特徵（講義一）",
    "隨機森林（分類）": "Bagging＋Tree（講義三）",
    "XGBoost（分類）": "Boosting（講義三）",
    "LightGBM（分類）": "Boosting（講義三）",
    "KNN（分類）": "以距離投票；需標準化（講義一）",
    "Extra Trees（分類）": "Bagging 變形（講義三）",
    "AdaBoost（分類）": "Boosting（講義三）",
    "Gradient Boosting（分類）": "Boosting（講義三）",
    "DNN（分類，MLP）": "多層神經網路，以 sklearn MLP 實作；需標準化（講義二）",
    "K-Means": "需標準化；群數事先設定，可用 Elbow 與側影判斷（講義四）",
    "階層式分群": "樹狀圖判斷群數；樣本大時計算量大（講義四）",
    "DBSCAN": "半徑與最少樣本數分群，可識別離群值（講義四）",
}

PRIMARY_METRIC = {
    "regression": "PassRate",
    "classification": "F1",
    "clustering": "ARI (external)",
}

HIGHER_IS_BETTER = {
    "MAE": False, "RMSE": False, "R2": True, "MAPE": False, "PassRate": True,
    "Accuracy": True, "Precision": True, "Recall": True, "F1": True, "ROC-AUC": True,
    "Silhouette": True, "ARI (external)": True, "NMI (external)": True,
}


def get_categorical_target_candidates(df):
    """找出可作為外部驗證標籤的類別欄位（ARI、NMI 只適用於類別標籤）。"""
    candidates = []
    for col in df.columns:
        series = df[col].dropna()
        if series.empty:
            continue
        is_text = (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or isinstance(df[col].dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(series)
        )
        if is_text and 2 <= series.nunique() <= 20:
            candidates.append(col)
        elif pd.api.types.is_integer_dtype(series) and 2 <= series.nunique() <= 10:
            candidates.append(col)
    return candidates


# ============================================================
# 4. 互動選擇
# ============================================================

STANDARD_PARAMS_FILENAME = "standardization_params.json"  # Part_b 設定檔


def find_pairs(folder):
    """找出 Part_b 輸出的訓練／測試檔配對：{資料名: (train_path, test_path)}。"""
    pairs = {}
    for train_path in sorted(glob.glob(str(Path(folder) / "*_train_std.csv"))):
        stem = Path(train_path).name[: -len("_train_std.csv")]
        test_path = Path(folder) / f"{stem}_test_std.csv"
        if test_path.exists():
            pairs[stem] = (train_path, str(test_path))
    return pairs


def find_part_b_folder(state):
    """從流程狀態找出最近一次 Part_b 的輸出資料夾（outputs/<資料名>/part_b）。"""
    for entry in reversed(state.get("history", [])):
        if entry.get("step") == "part_b" and entry.get("output"):
            return Path(entry["output"]).parent
    return None


def read_part_b_choices(folder, report):
    """讀取 Part_b 的設定（切分方式、時間欄位等）；找不到時回傳空字典。"""
    path = Path(folder) / STANDARD_PARAMS_FILENAME
    if not path.exists():
        report.write("未找到 Part_b 設定檔。")
        return {}
    try:
        choices = json.loads(path.read_text(encoding="utf-8")).get("choices", {})
    except (json.JSONDecodeError, AttributeError) as error:
        report.write(f"Part_b 設定檔讀取失敗（{error}）。")
        return {}
    report.write(f"已讀取 Part_b 設定檔：{path.resolve()}")
    return choices


MODEL_CONFIG_FILENAME = "model_config_part3.json"   # Part 3 的模型參數設定檔（分類與迴歸）
# False：一律使用預設參數，不讀取設定檔（目前預設）；之後做模型優化時改為 True 即會套用設定檔。
USE_MODEL_CONFIG = False
_CONFIG_DIR = Path(__file__).resolve().parent


def write_config_template_part3(task_type):
    """設定檔不存在時，產生該任務模型的範本（params 留空）。"""
    template = {
        "_說明": ("params 填入要覆寫的模型參數（鍵名需與 sklearn／套件相同）；"
                  "以 _ 開頭的鍵會被忽略。參數應依訓練集的交叉驗證選定。"),
    }
    for task in ("classification", "regression"):
        template[task] = {name: {"params": {}} for name in MODEL_CATALOG[task]}
    (_CONFIG_DIR / MODEL_CONFIG_FILENAME).write_text(
        json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")


def apply_model_overrides(task_type, overrides, report):
    """
    以字典覆寫監督式模型（分類或迴歸）的參數。overrides 格式：
    {模型名稱: {"params": {...}}}；以 _ 開頭的鍵忽略。回傳 {模型名稱: 已套用參數}。
    """
    report.write("提醒：參數應依訓練集的交叉驗證選定；若依測試集結果挑選，測試結果會偏樂觀。")
    applied = {}
    for name, spec in overrides.items():
        if name.startswith("_"):
            continue
        if name not in MODEL_CATALOG[task_type]:
            report.write(f"提醒：設定中的模型「{name}」不存在於{task_type}，已忽略。")
            continue
        entry = MODEL_CATALOG[task_type][name]
        if not entry["available"]():
            report.write(f"提醒：「{name}」未安裝對應套件，設定略過。")
            continue
        params = {k: (tuple(v) if isinstance(v, list) else v)
                  for k, v in spec.get("params", {}).items()}
        try:
            trial = entry["build"]()
            valid_keys = set(trial.get_params(deep=True).keys())
            bad = [k for k in params if k not in valid_keys]
            if bad:
                report.write(f"提醒：「{name}」的參數名稱不認可，已略過此模型的設定：{bad}")
                continue
            trial.set_params(**params)
        except Exception as error:
            report.write(f"提醒：「{name}」參數設定失敗（{type(error).__name__}: {error}），已略過。")
            continue
        if params:
            orig_build = entry["build"]
            entry["build"] = (lambda ob=orig_build, p=params: ob().set_params(**p))
            applied[name] = params
            report.write(f"已套用「{name}」：參數 {params}")
    return applied


def apply_model_config(task_type, report):
    """讀取 model_config_part3.json；不存在時產生範本。clustering 不使用此設定。"""
    if task_type == "clustering":
        return {}
    path = _CONFIG_DIR / MODEL_CONFIG_FILENAME
    if not path.exists():
        write_config_template_part3(task_type)
        report.write(f"未找到 {MODEL_CONFIG_FILENAME}，已產生範本；本次使用預設參數。")
        return {}
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{MODEL_CONFIG_FILENAME} 格式錯誤：{error}") from error
    report.write(f"已讀取模型設定檔：{path.resolve()}")
    return apply_model_overrides(task_type, cfg.get(task_type, {}), report)


def model_display_name(task_type, name):
    info = MODEL_CATALOG[task_type][name]
    note = MODEL_NOTE.get(name, "")
    if info["available"]():
        return f"{name}｜{note}" if note else name
    return f"{name}（未安裝，需先安裝套件，本次將跳過）"


def interactive_setup(df, preset=None, part_b_choices=None):
    """互動選擇任務、Target、ID、Leakage 與模型；preset 為共用設定。"""
    preset = preset or {}
    columns = list(df.columns)

    task_options = ["分類（classification）", "迴歸（regression）", "分群（clustering）"]
    if preset.get("task_type") in ("classification", "regression", "clustering"):
        task_type = preset["task_type"]
        print(f"任務類型沿用共用設定：{task_type}")
    else:
        task_choice = ask_choice("請選擇任務類型：", task_options)
        task_type = {
            task_options[0]: "classification",
            task_options[1]: "regression",
            task_options[2]: "clustering",
        }[task_choice]

    if task_type == "clustering":
        if "target" in preset and preset["target"] is None:
            target = None
            print("沿用共用設定：分群不使用 Target。")
        else:
            cat_candidates = get_categorical_target_candidates(df)
            labels = [
                f"{c}（整數欄位，請確認是否為類別）"
                if pd.api.types.is_integer_dtype(df[c].dropna()) else c
                for c in cat_candidates
            ]
            no_label = "不使用外部標籤（只計算 Silhouette）"
            chosen_label = ask_choice(
                "選擇外部驗證標籤（可略過；不會作為分群特徵）：",
                labels + [no_label])
            target = (
                None if chosen_label == no_label
                else cat_candidates[labels.index(chosen_label)]
            )
    else:
        if preset.get("target") in columns:
            target = preset["target"]
            print(f"Target 沿用共用設定：{target}")
        else:
            target = ask_choice("請選擇 Target（Y）欄位：", columns)

    feature_pool = [c for c in columns if c != target]
    if "id_cols" in preset:
        id_cols = [c for c in preset["id_cols"] if c in feature_pool]
        leakage_cols = [c for c in preset.get("leakage_cols", [])
                        if c in feature_pool and c not in id_cols]
        print(f"ID 欄位沿用共用設定：{', '.join(id_cols) or '無'}；"
              f"Leakage 欄位沿用共用設定：{', '.join(leakage_cols) or '無'}")
    else:
        suggested_ids, id_reasons = suggest_excluded_columns(df, feature_pool)
        for col, count in text_columns_to_review(
                df, [c for c in feature_pool if c not in suggested_ids]):
            print(f"提醒：字串欄位「{col}」有 {count:,} 種值，若為 ID 或不需要，請排除（否則會產生大量類別欄位）。")
        id_cols = ask_multi_choice_default(
            "請選擇 ID 欄位（不作為特徵）。系統已先預設排除以下欄位，可自行修改：",
            feature_pool, suggested_ids, id_reasons)
        remaining = [c for c in feature_pool if c not in id_cols]
        leakage_cols = ask_multi_choice("請選擇疑似 Leakage 欄位（可多選，不作為特徵）：", remaining)

    model_names = list(MODEL_CATALOG[task_type].keys())
    display_options = [model_display_name(task_type, n) for n in model_names]
    selected_idx = ask_multi_choice_index(
        f"請選擇要比較的模型（任務：{task_type}）：", display_options, allow_empty=False)
    selected_models = [model_names[i] for i in selected_idx]

    pb = part_b_choices or {}
    time_col = None
    if pb:
        # 有 Part_b 切分：沿用其切分方式，不再詢問
        if pb.get("split_method", "random") == "random":
            split_type = "random"
            print("切分方式沿用 Part_b：隨機分層切分")
        else:
            split_type, time_col = "time", pb.get("time_col")
            if time_col not in columns:
                raise ValueError(f"Part_b 的時間欄位「{time_col}」不在輸出檔中，無法進行時間切分。")
            print(f"切分方式沿用 Part_b：時間切分（時間欄位：{time_col}）")
    else:
        # 無 Part_b：由 Part 3 自行切分（交叉驗證）
        split_options = ["隨機切分（最多 {} 折交叉驗證，固定 random_state=42）".format(CV_FOLDS),
                         "時間切分（依指定時間欄位排序）"]
        split_choice = ask_choice("請選擇資料切分方式：", split_options)
        split_type = "random" if split_choice == split_options[0] else "time"
        if split_type == "time":
            time_candidates = [c for c in columns if c not in id_cols and c != target]
            time_col = ask_choice("請選擇時間欄位（較早者訓練、較晚者測試）：", time_candidates)

    return {
        "task_type": task_type,
        "target": target,
        "id_cols": id_cols,
        "leakage_cols": leakage_cols,
        "models": selected_models,
        "split_type": split_type,
        "time_col": time_col,
    }


# ============================================================
# 5. 特徵前處理
# ============================================================

def build_feature_frame(df, setup, report=None):
    excluded = set(setup.get("id_cols", [])) | set(setup.get("leakage_cols", []))
    if setup.get("target") is not None:
        excluded.add(setup["target"])
    if setup["time_col"]:
        excluded.add(setup["time_col"])
    feature_cols = [c for c in df.columns if c not in excluded]
    X = df[feature_cols].copy()

    for col in list(X.columns):
        if is_datetime_like(X[col]):
            dt = pd.to_datetime(X[col], errors="coerce")
            X[col] = dt.astype("int64") // 10**9
            X.loc[dt.isna(), col] = np.nan

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in numeric_cols]

    feature_list = X.columns.tolist()
    msg = f"實際進入模型的特徵（{len(feature_list)} 個）：{feature_list}"
    if report is not None:
        report.write(msg)
    else:
        print(msg)
    return X, numeric_cols, cat_cols


def build_preprocessor(numeric_cols, cat_cols, scale_numeric):
    """Part 3 前處理：與 Part 4 共用 model_preprocessing 的規則（類別值轉字串、補值、One-Hot），輸出稠密矩陣。"""
    return shared_build_preprocessor(numeric_cols, cat_cols,
                                     scale_numeric=scale_numeric, dense_output=True)


def suggest_kmeans(X, numeric_cols, cat_cols, output_dir, report):
    """計算 K-Means 群數參考（Elbow 與平均側影值），輸出表格與圖，不詢問使用者。回傳 dict。"""
    pre = build_preprocessor(numeric_cols, cat_cols, scale_numeric=True)
    X_proc = clone(pre).fit_transform(X)

    ks, inertias, rows = [], [], []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X_proc)
        sil = silhouette_score(X_proc, km.labels_) if k < len(X_proc) else np.nan
        ks.append(k)
        inertias.append(km.inertia_)
        rows.append([str(k), f"{km.inertia_:.2f}", "-" if pd.isna(sil) else f"{sil:.4f}"])
    report.write(format_table(
        ["群數 k", "組內變異（Inertia）", "平均側影值"],
        rows, ["right", "right", "right"]))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, inertias, marker="o")
    ax.set_xlabel("Number of clusters k")
    ax.set_ylabel("Inertia (within-cluster variance)")
    ax.set_title("Elbow Method for K-Means")
    ax.set_xticks(ks)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = Path(output_dir) / ELBOW_PLOT_FILENAME
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    report.write(f"Elbow 圖已輸出：{path.resolve()}")
    report.write("說明：Elbow 取斜率由陡轉緩的拐點；側影值越高代表分群越清楚。兩者需一起判斷。")
    return {"ks": ks, "inertias": inertias, "rows": rows, "plot_path": str(path)}


def suggest_dbscan(X, numeric_cols, cat_cols, output_dir, report, min_samples):
    """計算 K-distance 參考值並輸出圖，不詢問使用者。回傳 dict。"""
    pre = build_preprocessor(numeric_cols, cat_cols, scale_numeric=True)
    X_proc = clone(pre).fit_transform(X)
    nn = NearestNeighbors(n_neighbors=min_samples).fit(X_proc)
    dist, _ = nn.kneighbors(X_proc)
    kdist = np.sort(dist[:, -1])[::-1]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(len(kdist)), kdist)
    ax.set_xlabel("Points sorted by distance (descending)")
    ax.set_ylabel(f"Distance to {min_samples}-th nearest neighbor")
    ax.set_title("K-distance Plot (choose eps at the knee)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = Path(output_dir) / KDIST_PLOT_FILENAME
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    p50, p90, p95 = np.percentile(kdist, [50, 90, 95])
    report.write(f"\nK-distance 圖已輸出：{path}")
    report.write(
        f"K-distance 參考值（k={min_samples}）：中位數 {p50:.4f}、"
        f"第 90 百分位 {p90:.4f}、第 95 百分位 {p95:.4f}。"
        "請以圖中拐點（曲線由平緩轉陡處）作為 eps 的參考。"
    )
    return {"p50": float(p50), "p90": float(p90), "p95": float(p95), "plot_path": str(path)}


def ask_clustering_params(df, setup, output_dir, report):
    """
    分群參數的問答：先計算參考（suggest_*），再請使用者輸入，最後寫入執行期設定。
    計算與提問分開，之後 Streamlit 可直接改用 suggest_* 的結果顯示。
    """
    X, numeric_cols, cat_cols = build_feature_frame(df, setup, report=None)
    X = X.reset_index(drop=True)

    if "K-Means" in setup["models"]:
        print("\nK-Means 群數設定（Elbow Method 與平均側影法）")
        suggest_kmeans(X, numeric_cols, cat_cols, output_dir, report)
        k = ask_positive_number("請輸入 K-Means 群數 k（至少為 2）", DEFAULT_N_CLUSTERS, cast=int)
        while k < 2:
            print("群數至少為 2，請重新輸入。")
            k = ask_positive_number("請輸入 K-Means 群數 k（至少為 2）", DEFAULT_N_CLUSTERS, cast=int)
        KMEANS_RUNTIME["n_clusters"] = k
        report.write(f"K-Means 群數：k = {k}")

    if "DBSCAN" in setup["models"]:
        print("\nDBSCAN 參數設定")
        min_samples = int(ask_positive_number("請輸入 min_samples（每群最少樣本數）", 5, cast=int))
        ref = suggest_dbscan(X, numeric_cols, cat_cols, output_dir, report, min_samples)
        eps = ask_positive_number("請輸入 eps（依 K-distance 圖的拐點）", round(ref["p90"], 4))
        DBSCAN_RUNTIME["eps"] = eps
        DBSCAN_RUNTIME["min_samples"] = min_samples
        report.write(f"DBSCAN 參數：eps = {eps}、min_samples = {min_samples}")


# ============================================================
# 6. 切分與交叉驗證
# ============================================================

def classification_cv_folds(y):
    """依最少類別筆數取得可用的分層交叉驗證折數。"""
    counts = pd.Series(y).value_counts(dropna=True)
    if counts.empty:
        return 0
    return min(CV_FOLDS, int(counts.min()))


def regression_cv_folds(y):
    """小樣本迴歸最多使用樣本數個 K 折。"""
    return min(CV_FOLDS, len(pd.Series(y).dropna()))


def make_cv_splitter(setup, y=None):
    if setup["split_type"] == "time":
        return TimeSeriesSplit(n_splits=CV_FOLDS)
    if setup["task_type"] == "classification":
        n_splits = classification_cv_folds(y)
        if n_splits < 2:
            raise ValueError(
                "分類交叉驗證至少需要每個 Target 類別有 2 筆訓練資料；"
                "目前資料不足，請增加少數類別樣本。"
            )
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    n_splits = regression_cv_folds(y)
    if n_splits < 2:
        raise ValueError("迴歸交叉驗證至少需要 2 筆訓練資料。")
    return KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def time_parse_mask(df, setup, report):
    """檢查時間欄位；回傳可解析列的遮罩，無法解析或空值列排除並列出筆數與範例。"""
    col = df[setup["time_col"]]
    if pd.api.types.is_numeric_dtype(col):
        ok = col.notna()
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ok = pd.to_datetime(col, errors="coerce").notna()
    bad = int((~ok).sum())
    if bad > 0:
        examples = col[~ok].dropna().astype(str).unique()[:5].tolist()
        shown = examples if examples else "（皆為空值）"
        report.write(
            f"提醒：時間欄位「{setup['time_col']}」有 {bad:,} 筆無法解析或為空值，"
            f"已排除於時間切分之外。範例：{shown}")
    else:
        report.write(f"時間欄位「{setup['time_col']}」全部可解析，無排除列。")
    return ok.values


def get_time_order(df, setup):
    """回傳依時間排序的索引；呼叫前應已由 time_parse_mask 排除無法解析的列。"""
    col = df[setup["time_col"]]
    if pd.api.types.is_numeric_dtype(col):
        values = col.values
    else:
        values = pd.to_datetime(col, errors="coerce").values
    return np.argsort(values, kind="stable")


# ============================================================
# 7. 評估（同時計算訓練與測試指標）
# ============================================================

def evaluate_regression(model, X_tr, y_tr, X_te, y_te, skipped_counter):
    """回傳 train_* 與 test_* 迴歸指標（含通過率）。skipped_counter 記錄略過筆數。"""
    model.fit(X_tr, y_tr)
    out = {}
    for prefix, X_, y_ in (("train", X_tr, y_tr), ("test", X_te, y_te)):
        pred = np.asarray(model.predict(X_), dtype=float)
        y_arr = np.asarray(y_, dtype=float)
        out[f"{prefix}_MAE"] = mean_absolute_error(y_arr, pred)
        out[f"{prefix}_RMSE"] = float(np.sqrt(mean_squared_error(y_arr, pred)))
        out[f"{prefix}_R2"] = r2_score(y_arr, pred)
        if np.all(y_arr != 0):
            out[f"{prefix}_MAPE"] = mean_absolute_percentage_error(y_arr, pred) * 100
        valid = y_arr != 0
        skipped_counter[prefix] = skipped_counter.get(prefix, 0) + int((~valid).sum())
        if valid.any():
            pct_err = np.abs(y_arr[valid] - pred[valid]) / np.abs(y_arr[valid])
            out[f"{prefix}_PassRate"] = float((pct_err <= PASS_ERROR_THRESHOLD).mean())
        else:
            out[f"{prefix}_PassRate"] = np.nan
    return out


def evaluate_classification(model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    classes = np.unique(y_tr)
    avg = "binary" if len(classes) == 2 else "macro"
    out = {}
    for prefix, X_, y_ in (("train", X_tr, y_tr), ("test", X_te, y_te)):
        pred = model.predict(X_)
        out[f"{prefix}_Accuracy"] = accuracy_score(y_, pred)
        out[f"{prefix}_Precision"] = precision_score(y_, pred, average=avg, zero_division=0)
        out[f"{prefix}_Recall"] = recall_score(y_, pred, average=avg, zero_division=0)
        out[f"{prefix}_F1"] = f1_score(y_, pred, average=avg, zero_division=0)
        if len(classes) == 2:
            tn, fp, fn, tp = confusion_matrix(y_, pred, labels=classes).ravel()
            out[f"{prefix}_TypeI"] = fp / (fp + tn) if (fp + tn) else np.nan
            out[f"{prefix}_TypeII"] = fn / (fn + tp) if (fn + tp) else np.nan
        try:
            if len(classes) == 2:
                proba = model.predict_proba(X_)[:, 1]
                out[f"{prefix}_ROC-AUC"] = roc_auc_score(y_, proba)
            else:
                proba = model.predict_proba(X_)
                out[f"{prefix}_ROC-AUC"] = roc_auc_score(
                    y_, proba, multi_class="ovr", average="macro")
        except Exception:
            out[f"{prefix}_ROC-AUC"] = np.nan
    return out


def evaluate_clustering(model, X_all, y_true):
    """
    分群評估：
    - 內部指標（不使用 Target）：Silhouette
    - 外部驗證（需類別標籤，教材未提及）：ARI、NMI
    """
    labels = model.fit_predict(X_all)
    out = {"Silhouette": np.nan, "ARI (external)": np.nan, "NMI (external)": np.nan}
    mask = labels != -1
    unique_labels = np.unique(labels[mask])
    if len(unique_labels) >= 2 and mask.sum() > len(unique_labels):
        try:
            out["Silhouette"] = silhouette_score(X_all[mask], labels[mask])
        except Exception:
            pass
    if y_true is not None:
        out["ARI (external)"] = adjusted_rand_score(y_true, labels)
        out["NMI (external)"] = normalized_mutual_info_score(y_true, labels)
    return out


def run_holdout(setup, X, numeric_cols, cat_cols, y, X_te, y_te, model_name, skipped_counter):
    """以 Part_b 的獨立測試集評估一次；模型只用訓練集擬合。"""
    task = setup["task_type"]
    info = MODEL_CATALOG[task][model_name]
    preprocessor = build_preprocessor(numeric_cols, cat_cols, scale_numeric=info["scale"])
    model = Pipeline([("pre", clone(preprocessor)), ("model", info["build"]())])
    if task == "regression":
        return evaluate_regression(model, X, y, X_te, y_te, skipped_counter)
    return evaluate_classification(model, X, y, X_te, y_te)


def run_cv(setup, df, X, numeric_cols, cat_cols, y, model_name, skipped_counter):
    task = setup["task_type"]
    info = MODEL_CATALOG[task][model_name]
    preprocessor = build_preprocessor(numeric_cols, cat_cols, scale_numeric=info["scale"])

    if task == "clustering":
        X_proc = clone(preprocessor).fit_transform(X)
        return [evaluate_clustering(info["build"](), X_proc, y)]

    if setup["split_type"] == "time":
        order = get_time_order(df, setup)
        X_iter = X.iloc[order].reset_index(drop=True)
        y_iter = y.iloc[order].reset_index(drop=True)
    else:
        X_iter, y_iter = X, y
    splitter = make_cv_splitter(setup, y_iter)

    fold_metrics = []
    split_y = y_iter if task == "classification" else None
    for tr_idx, te_idx in splitter.split(X_iter, split_y):
        X_tr, X_te = X_iter.iloc[tr_idx], X_iter.iloc[te_idx]
        y_tr, y_te = y_iter.iloc[tr_idx], y_iter.iloc[te_idx]
        model = Pipeline([
            ("pre", clone(preprocessor)),
            ("model", info["build"]()),
        ])
        if task == "regression":
            m = evaluate_regression(model, X_tr, y_tr, X_te, y_te, skipped_counter)
        else:
            m = evaluate_classification(model, X_tr, y_tr, X_te, y_te)
        fold_metrics.append(m)
    return fold_metrics


# ============================================================
# 8. 結果整理與輸出
# ============================================================

def write_holdout_table(holdout, output_dir, report):
    section(report, "【2b. Part_b 獨立測試集結果（每個模型只評估一次）】")
    keys, rows = None, []
    for name, m in holdout.items():
        if not m:
            rows.append([name, "執行失敗"])
            continue
        test_keys = [k for k in m if k.startswith("test_")]
        keys = keys or test_keys
        cells = []
        for k in keys:
            v = m.get(k)
            cells.append(f"{v:.4f}" if isinstance(v, (int, float, np.floating)) and pd.notna(v)
                         else str(v))
        rows.append([name] + cells)
    if not keys:
        report.write("沒有可用的獨立測試結果。")
        return
    report.write(format_table(["模型"] + keys, rows, ["left"] + ["right"] * len(keys)))
    pd.DataFrame(rows, columns=["模型"] + keys).to_csv(
        Path(output_dir) / "holdout_test_results.csv", index=False, encoding="utf-8-sig")
    report.write("說明：此表為 Part_b 切好的測試集結果，模型未見過測試資料，不用於挑選參數。")


def summarize_results(results):
    """各折平均、標準差，並計算差距 gap = test 平均 − train 平均。"""
    rows = []
    for model_name, folds in results.items():
        if not folds:
            continue
        row = {"模型": model_name}
        metric_keys = list(folds[0].keys())
        for key in metric_keys:
            vals = [f[key] for f in folds if f.get(key) is not None]
            vals = [v for v in vals if not (isinstance(v, float) and np.isnan(v))]
            if vals:
                row[f"{key}_mean"] = float(np.mean(vals))
                row[f"{key}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            else:
                row[f"{key}_mean"] = np.nan
                row[f"{key}_std"] = np.nan
        bases = {k[len("test_"):] for k in metric_keys if k.startswith("test_")}
        for base in bases:
            te = row.get(f"test_{base}_mean", np.nan)
            tr = row.get(f"train_{base}_mean", np.nan)
            row[f"{base}_gap"] = te - tr if pd.notna(te) and pd.notna(tr) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def overfit_hint(summary_df, task, time_split):
    """依教材原則（訓練很準、測試不準）提示過擬合風險；門檻為經驗值。"""
    if task == "clustering":
        return ["分群任務無訓練／測試之分，不計算過擬合風險。"]

    hints = []
    threshold = OVERFIT_GAP_THRESHOLD["RMSE_ratio"]
    note = f"（經驗門檻 {threshold:.0%}，待確認）"
    time_note = "（時間切分：差距可能含時間趨勢，請謹慎解讀）" if time_split else ""
    for _, r in summary_df.iterrows():
        name = r["模型"]
        if task == "regression":
            tr = r.get("train_RMSE_mean", np.nan)
            te = r.get("test_RMSE_mean", np.nan)
            if pd.notna(tr) and pd.notna(te) and tr > 0:
                ratio = (te - tr) / tr
                if ratio >= threshold:
                    hints.append(f"{name}：測試 RMSE 比訓練高 {ratio:.1%}，"
                                 f"過擬合風險高（訓練很準、測試不準）。{note}{time_note}")
                else:
                    hints.append(f"{name}：測試 RMSE 比訓練高 {ratio:.1%}，"
                                 f"過擬合風險較低。{note}{time_note}")
        else:
            tr = r.get("train_F1_mean", np.nan)
            te = r.get("test_F1_mean", np.nan)
            if pd.notna(tr) and pd.notna(te):
                hints.append(f"{name}：訓練 F1 − 測試 F1 = {tr - te:+.4f}"
                             "（分類暫未設門檻，僅列出差距）。")
    return hints


def write_compact_table(summary_df, task, report):
    """精簡比較表（TXT）。"""
    if task == "clustering":
        headers = ["模型", "Silhouette", "ARI (external)", "NMI (external)"]
        rows = []
        for _, r in summary_df.iterrows():
            row = [r["模型"]]
            for m in headers[1:]:
                v = r.get(f"{m}_mean", np.nan)
                row.append("-" if pd.isna(v) else f"{v:.4f}")
            rows.append(row)
        report.write(format_table(headers, rows, ["left"] + ["right"] * 3))
        return

    metrics = ["PassRate", "RMSE"] if task == "regression" else ["F1", "Accuracy"]
    headers = ["模型"]
    for m in metrics:
        headers += [f"train {m}", f"test {m}", f"差距 {m}"]
    rows = []
    for _, r in summary_df.iterrows():
        row = [r["模型"]]
        for m in metrics:
            tr = r.get(f"train_{m}_mean", np.nan)
            te = r.get(f"test_{m}_mean", np.nan)
            gap = r.get(f"{m}_gap", np.nan)
            row.append("-" if pd.isna(tr) else f"{tr:.4f}")
            row.append("-" if pd.isna(te) else f"{te:.4f}")
            row.append("-" if pd.isna(gap) else f"{gap:+.4f}")
        rows.append(row)
    report.write(format_table(headers, rows, ["left"] + ["right"] * (len(headers) - 1)))


def write_type_errors(summary_df, report):
    """二元分類的型一（偽陽性率）與型二（偽陰性率）誤差，僅列測試集平均。"""
    if "test_TypeI_mean" not in summary_df.columns:
        return
    rows = []
    for _, r in summary_df.iterrows():
        t1 = r.get("test_TypeI_mean", np.nan)
        t2 = r.get("test_TypeII_mean", np.nan)
        if pd.isna(t1) and pd.isna(t2):
            continue
        rows.append([r["模型"],
                     "-" if pd.isna(t1) else f"{t1:.4f}",
                     "-" if pd.isna(t2) else f"{t2:.4f}"])
    if not rows:
        return
    report.write("\n型一、型二誤差（僅二元分類，測試集平均）：")
    report.write(format_table(
        ["模型", "型一誤差（偽陽性率 FPR）", "型二誤差（偽陰性率 FNR）"],
        rows, ["left", "right", "right"]))
    report.write("說明：型一誤差 = 偽陽性數 ÷ 實際陰性數；型二誤差 = 偽陰性數 ÷ 實際陽性數。"
                 "陽性類別取排序後的第二個類別。多類別分類不計算。")


def write_full_csv(summary_df, output_dir, report):
    csv_path = Path(output_dir) / COMPARISON_CSV_FILENAME
    summary_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    report.write(f"完整比較表（所有指標）已輸出至 CSV：{csv_path.resolve()}")


def write_ranking(summary_df, task, report):
    """排名：迴歸以測試通過率由高到低，同分以測試 RMSE 由小到大；分群以 ARI。"""
    if task == "regression":
        pr_col, rmse_col = "test_PassRate_mean", "test_RMSE_mean"
        valid = summary_df.dropna(subset=[pr_col, rmse_col]).copy()
        valid = valid.sort_values([pr_col, rmse_col], ascending=[False, True]).reset_index(drop=True)
        rows = [[str(i + 1), r["模型"], f"{r[pr_col]:.4f}", f"{r[rmse_col]:.4f}"]
                for i, r in valid.iterrows()]
        report.write("\n排名依據：測試集通過率（PassRate）由高到低；同分以測試 RMSE 由小到大。")
        report.write(format_table(["名次", "模型", "測試通過率", "測試 RMSE"],
                                  rows, ["right", "left", "right", "right"]))
        return

    primary = PRIMARY_METRIC[task]
    col = f"test_{primary}_mean" if task == "classification" else f"{primary}_mean"
    if col not in summary_df.columns:
        report.write(f"提醒：主要指標 {primary} 無有效數值，無法排名。")
        return
    valid = summary_df.dropna(subset=[col]).copy()
    ascending = not HIGHER_IS_BETTER.get(primary, True)
    valid = valid.sort_values(col, ascending=ascending).reset_index(drop=True)
    rows = [[str(i + 1), r["模型"], f"{r[col]:.4f}"] for i, r in valid.iterrows()]
    report.write(f"\n依主要指標 {primary} 排名：")
    report.write(format_table(["名次", "模型", primary], rows, ["right", "left", "right"]))


def _save_bar(models, values, errs, title, ylabel, path, ylim=None, legend=None, hline=None):
    fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.6), 5.5))
    x = np.arange(len(models))
    if legend is None:
        ax.bar(x, values, yerr=errs, capsize=5, color="#4C72B0")
    else:
        width = 0.38
        ax.bar(x - width / 2, values[0], width, yerr=errs[0], capsize=4,
               color="#8FB3DE", label=legend[0])
        ax.bar(x + width / 2, values[1], width, yerr=errs[1], capsize=4,
               color="#4C72B0", label=legend[1])
    if hline is not None:
        ax.axhline(hline[0], color="red", linestyle="--", linewidth=1.2,
                   label=hline[1])
    if legend is not None or hline is not None:
        ax.legend()
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(*ylim)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_barplots(summary_df, task, output_dir, report):
    """迴歸：RMSE、PassRate 各一張；分類：F1 一張；分群：ARI 一張。"""
    try:
        models = [MODEL_EN_NAME.get(m, m) for m in summary_df["模型"].tolist()]
        if task == "clustering":
            col, std = "ARI (external)_mean", "ARI (external)_std"
            if col not in summary_df.columns:
                report.write("提醒：無 ARI 結果，略過長條圖。")
                return
            path = Path(output_dir) / CLUSTER_BARPLOT_FILENAME
            _save_bar(models, summary_df[col].fillna(0).values,
                      summary_df[std].fillna(0).values,
                      "Clustering by ARI (external validation)", "ARI", path)
            report.write(f"圖表輸出：{path}")
            return

        if task == "regression":
            charts = [
                ("RMSE", RMSE_BARPLOT_FILENAME,
                 "Model Comparison by RMSE (mean ± std)", None),
                ("PassRate", PASSRATE_BARPLOT_FILENAME,
                 "Model Comparison by Pass Rate (mean ± std)", (0, 1.05)),
            ]
        else:
            charts = [("F1", F1_BARPLOT_FILENAME,
                       "Model Comparison by F1 (mean ± std)", (0, 1.05))]

        for metric, fname, title, ylim in charts:
            tr_col, te_col = f"train_{metric}_mean", f"test_{metric}_mean"
            if te_col not in summary_df.columns:
                report.write(f"提醒：無 {metric} 結果，略過長條圖。")
                continue
            path = Path(output_dir) / fname
            _save_bar(
                models,
                [summary_df[tr_col].fillna(0).values, summary_df[te_col].fillna(0).values],
                [summary_df[f"train_{metric}_std"].fillna(0).values,
                 summary_df[f"test_{metric}_std"].fillna(0).values],
                title, metric, path, ylim=ylim,
                legend=(f"Train {metric}", f"Test {metric}"),
                hline=(PASS_RATE_REQUIRED, "Textbook threshold (0.75)")
                if metric == "PassRate" else None,
            )
            report.write(f"圖表輸出：{path}")
    except Exception as error:
        plt.close("all")
        report.write(f"提醒：長條圖輸出失敗（{type(error).__name__}: {error}）。")


def write_setup_summary(df, setup, report):
    section(report, "【0. 使用者設定】")
    if setup["task_type"] == "clustering":
        split_text = "分群（不切分）"
    elif setup["split_type"] == "random":
        target_values = df[setup["target"]].dropna()
        folds = (classification_cv_folds(target_values)
                 if setup["task_type"] == "classification"
                 else regression_cv_folds(target_values))
        split_text = f"隨機切分（{folds} 折交叉驗證）"
    else:
        split_text = f"時間切分（{setup['time_col']}）"
    target_label = setup.get("target")
    if target_label is None:
        target_label = "無（分群）"
    rows = [
        ["任務類型", setup["task_type"]],
        ["Target 欄位", target_label],
        ["ID 欄位", ", ".join(setup["id_cols"]) or "無"],
        ["Leakage 欄位", ", ".join(setup["leakage_cols"]) or "無"],
        ["比較模型", ", ".join(setup["models"])],
        ["切分方式", split_text],
        ["random_state", str(RANDOM_STATE)],
        ["樣本數", f"{len(df):,}"],
    ]
    report.write(format_table(["項目", "內容"], rows, ["left", "left"]))
    if setup["task_type"] == "clustering":
        if setup.get("target") is None:
            report.write(
                "說明：分群不使用 Target；僅計算 Silhouette 內部指標，"
                "無外部標籤可計算 ARI／NMI。"
            )
        else:
            report.write(
                "說明：分群任務的 Target 不作為輸入特徵，僅為類別標籤，用於外部驗證。"
                "Silhouette 為內部指標；ARI 與 NMI 為外部驗證，需已知分群標籤，教材未提及，僅供參考。"
            )
    if setup["task_type"] == "regression":
        report.write(
            "通過率說明：誤差百分比 = |實際值 − 估計值| ÷ |實際值|；"
            f"誤差 ≤ {PASS_ERROR_THRESHOLD:.0%} 視為通過；依教材第二部分，通過比例需達 {PASS_RATE_REQUIRED:.0%} 以上。"
        )


def write_split_info(df, setup, report):
    section(report, "【1. 切分資訊】")
    if setup["task_type"] != "clustering":
        report.write("切分來源：Part_b 切好的訓練檔與測試檔。交叉驗證只在訓練檔內進行；"
                     "測試檔只在最後評估一次。")
    if setup["task_type"] == "clustering":
        report.write("分群：整體資料一次分群，不切分。")
    elif setup["split_type"] == "random":
        method = "StratifiedKFold" if setup["task_type"] == "classification" else "KFold"
        target_values = df[setup["target"]].dropna()
        folds = (classification_cv_folds(target_values)
                 if setup["task_type"] == "classification"
                 else regression_cv_folds(target_values))
        report.write(f"隨機切分：{folds} 折交叉驗證（{method}，shuffle，random_state={RANDOM_STATE}）。")
    else:
        report.write(
            f"時間切分：依「{setup['time_col']}」排序，TimeSeriesSplit（{CV_FOLDS} 折），"
            "每折訓練集為較早期資料，測試集為較晚期資料；差距可能同時反映時間趨勢，"
            "不只是過擬合。"
        )


# ============================================================
# 9. 主流程
# ============================================================

def build_preset(state, columns, report):
    """依共用設定決定預設值：完整且使用者同意沿用 → 全部沿用；只有 Target → 只沿用 Target。"""
    saved = saved_setup(state, columns)
    if saved is None:
        return {}
    if "task_type" in saved and "id_cols" in saved:
        if ask_reuse_setup(saved):
            report.write(f"已沿用共用設定（來源：{saved.get('set_by')}）。")
            return saved
        return {}
    return {"target": saved["target"]}


def save_choices_to_setup(state, setup):
    """寫入共用設定（保留其他步驟已設定的欄位；Target 改變時清除舊設定）。"""
    old = state.get("setup") or {}
    keep = old if old.get("target") == setup["target"] else {}
    new = {**keep,
           "target": setup["target"],
           "task_type": setup["task_type"],
           "id_cols": list(setup.get("id_cols", [])),
           "leakage_cols": list(setup.get("leakage_cols", []))}
    save_setup(state, new, STEP_NAME)


def run_model_comparison(df, setup, output_dir, report, df_test=None):
    """Part 3 比較核心（不含問答）。setup 與分群參數由呼叫端提供。回傳 dict。"""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    write_setup_summary(df, setup, report)
    write_split_info(df, setup, report)

    if setup["task_type"] != "clustering" and setup["split_type"] == "time" and df_test is None:
        time_ok = time_parse_mask(df, setup, report)
        df = df.loc[time_ok].reset_index(drop=True)
        if len(df) <= CV_FOLDS:
            report.write("錯誤：時間欄位可解析的樣本數不足，無法進行時間切分。")
            return {"ok": False, "message": ""}

    X, numeric_cols, cat_cols = build_feature_frame(df, setup, report)
    y = df[setup["target"]] if setup.get("target") in df.columns else None

    if setup["task_type"] != "clustering":
        valid_mask = y.notna().values
        X = X.loc[valid_mask].reset_index(drop=True)
        y = y.loc[valid_mask].reset_index(drop=True)
        df_used = df.loc[valid_mask].reset_index(drop=True)
    else:
        df_used = df
        if y is not None:
            y = y.fillna("__missing__").astype(str).reset_index(drop=True)

    results = {}
    skipped_counter = {}
    for model_name in setup["models"]:
        report.write(f"\n執行中：{model_name} ...")
        progress.step(f"交叉驗證：{model_name}")
        try:
            results[model_name] = run_cv(
                setup, df_used, X, numeric_cols, cat_cols, y, model_name, skipped_counter)
        except Exception as error:
            report.write(f"  {model_name} 執行失敗：{type(error).__name__}: {error}")
            results[model_name] = []

    if setup["task_type"] == "regression":
        report.write(
            f"通過率計算略過實際值為 0 的筆數：train {skipped_counter.get('train', 0):,} 筆、"
            f"test {skipped_counter.get('test', 0):,} 筆（累計各折）。"
        )

    holdout = {}
    if setup["task_type"] != "clustering" and df_test is not None:
        X_te_full, _, _ = build_feature_frame(df_test, setup, None)
        X_te = X_te_full.reindex(columns=X.columns)
        te_valid = df_test[setup["target"]].notna().values
        X_te = X_te.loc[te_valid].reset_index(drop=True)
        y_te = df_test[setup["target"]].loc[te_valid].reset_index(drop=True)
        for model_name in setup["models"]:
            progress.step(f"測試集評估：{model_name}")
            try:
                holdout[model_name] = run_holdout(
                    setup, X, numeric_cols, cat_cols, y, X_te, y_te, model_name, skipped_counter)
            except Exception as error:
                report.write(f"  {model_name} 獨立測試失敗：{type(error).__name__}: {error}")
                holdout[model_name] = {}

    section(report, "【2. 模型比較結果】")
    summary_df = summarize_results(results)
    if summary_df.empty:
        report.write("沒有任何模型成功執行，無法產生比較表。")
        return {"ok": False, "message": ""}

    write_compact_table(summary_df, setup["task_type"], report)
    write_type_errors(summary_df, report)

    report.write("\n過擬合提示：")
    for hint in overfit_hint(summary_df, setup["task_type"],
                             time_split=(setup["split_type"] == "time")):
        report.write(f"  - {hint}")
    report.write(
        "說明：教材指出，訓練很準而測試不準、差距大即為過擬合徵兆；"
        "差距越大，模型越難推廣到未見過的資料。"
    )

    write_ranking(summary_df, setup["task_type"], report)
    write_full_csv(summary_df, output_dir, report)

    section(report, "【3. 長條圖】")
    save_barplots(summary_df, setup["task_type"], output_dir, report)

    if holdout:
        write_holdout_table(holdout, output_dir, report)

    return {"ok": True, "message": "", "summary_df": summary_df,
            "results": results, "skipped": skipped_counter, "holdout": holdout}


def main():
    state = load_state()
    gate = step_gate("Part 3 模型比較")
    if gate == "quit":
        print("已結束流程。")
        return
    if gate == "skip":
        print("已跳過 Part 3，輸入檔維持不變。")
        return

    folder = find_part_b_folder(state)
    pairs = find_pairs(folder) if (folder is not None and folder.exists()) else {}
    use_part_b = False
    if pairs:
        pick = ask_choice(
            "偵測到 Part_b 的切分結果，請選擇：",
            ["使用 Part_b 的訓練／測試檔（推薦，與 Part4 一致）",
             "不使用，直接選擇輸入檔（由本程式切分）"])
        use_part_b = pick.startswith("使用")

    if use_part_b:
        output_dir = make_output_dir(folder.parent.name, STEP_NAME)
        input_path = None
    else:
        input_path = choose_input(state)
        output_dir = make_output_dir(dataset_stem(input_path), STEP_NAME)
    report_path = output_dir / REPORT_FILENAME
    report = ReportWriter(report_path)

    try:
        if use_part_b:
            if len(pairs) == 1:
                stem = next(iter(pairs))
            else:
                stem = ask_choice("請選擇 Part_b 輸出的資料：", list(pairs.keys()))
            train_path, test_path = pairs[stem]
            train_df = pd.read_csv(train_path, encoding="utf-8-sig")
            test_df = pd.read_csv(test_path, encoding="utf-8-sig")
            part_b_choices = read_part_b_choices(folder, report)
            input_label = f"{Path(train_path).name}（Part_b 切分）"
        else:
            report.write("正在載入資料……")
            df = load_data(input_path)
            if df.empty or df.shape[1] == 0:
                report.write("錯誤：資料為空或沒有欄位。")
                return
            train_df, test_df = df, None
            part_b_choices = {}
            train_path = input_path
            input_label = f"{Path(input_path).name}（程式自行切分）"

        section(report, "Model Comparison（Part 3）")
        report.write(f"執行時間：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.write(f"輸入：{input_label}")

        preset = build_preset(state, list(train_df.columns), report)
        setup = interactive_setup(train_df, preset, part_b_choices)
        save_choices_to_setup(state, setup)

        runnable = []
        for name in setup["models"]:
            if MODEL_CATALOG[setup["task_type"]][name]["available"]():
                runnable.append(name)
            else:
                optional_requirements = Path(__file__).resolve().parent / "requirements-optional-models.txt"
                install_command = (f'"{sys.executable}" -m pip install -r '
                                   f'"{optional_requirements}"')
                platform_hint = (
                    "；macOS 若錯誤提到 libomp／OpenMP，請先執行 brew install libomp"
                    if sys.platform == "darwin" else ""
                )
                report.write(
                    f"\n提示：{name} 無法使用（{_unavailable_reason(name)}），本次跳過。"
                    f"（安裝指令：{install_command}{platform_hint}）"
                )
        setup["models"] = runnable
        if not runnable:
            report.write("沒有可執行的模型，程式結束。")
            return

        if USE_MODEL_CONFIG:
            apply_model_config(setup["task_type"], report)
        else:
            report.write("本次使用預設參數（未套用 model_config_part3.json）。")

        if setup["task_type"] == "clustering":
            df_all = train_df if test_df is None else pd.concat([train_df, test_df], ignore_index=True)
            ask_clustering_params(df_all, setup, output_dir, report)
            result = run_model_comparison(df_all, setup, output_dir, report)
        else:
            result = run_model_comparison(train_df, setup, output_dir, report, df_test=test_df)
        if not result["ok"]:
            if result["message"]:
                report.write(result["message"])
            return

        report.write(f"\nTXT 報告已輸出：{report_path.resolve()}")
        record_step(state, STEP_NAME, report_path, note=f"輸入：{Path(train_path).name}")

    except Exception as error:
        report.write("\n程式執行時發生錯誤：")
        report.write(f"{type(error).__name__}: {error}")
        raise
    finally:
        report.close()


if __name__ == "__main__":
    main()
