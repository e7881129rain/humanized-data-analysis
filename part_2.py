"""
Part 2 — ML Readiness Check（模型推薦版）
用途：依使用者選擇的 Target 與 Task Type，檢查資料是否適合建模，
      並依教材模型清單與規則提出排序推薦，列出每條命中規則。

設計原則
1. 直接讀取原始資料，不依賴 Part 1 的輸出檔。
2. 使用 input() 互動選擇 Target、Task Type、ID 欄位與疑似 Leakage 欄位。
3. 只做準備度檢查與模型推薦，不清洗資料、不訓練模型、不比較準確率。
4. 準確率比較交由 Part 3 處理。
5. 模型清單限縮於教材範圍（迴歸、分類、分群）。

需與 common.py 放在同一資料夾。

必要套件：
    python -m pip install pandas numpy openpyxl
"""

from pathlib import Path
from datetime import datetime
import unicodedata
import warnings

import numpy as np
import pandas as pd

from common import (
    ReportWriter,
    load_data,
    format_table,
    section,
    safe_percent,
    is_datetime_like,
    get_category_columns,
    get_numeric_columns,
    ask_choice,
    ask_multi_choice,
    load_state, record_step, choose_input, step_gate, dataset_stem, output_dir,
    saved_setup, save_setup, ask_reuse_setup,
)


# ============================================================
# 0. 使用者設定（可依教學資料調整門檻）
# ============================================================

# 輸入檔由流程選擇（common.choose_input），輸出位置為 outputs/<資料名>/part_2/
STEP_NAME = "part_2"
REPORT_FILENAME = "ML_Readiness_Report.txt"

# 小樣本門檻：列數低於此值，不推薦需要大量資料的模型（如 DNN，本版未納入）
SMALL_SAMPLE_THRESHOLD = 1000

# 不平衡門檻：最大類別 / 最小類別 >= 此值，視為不平衡
IMBALANCE_RATIO_LIMIT = 4

# 高基數門檻：類別欄位唯一值數超過此值，視為高基數
HIGH_CARDINALITY_LIMIT = 20

# 高缺失門檻：欄位缺失比例 >= 此值，提醒先處理
HIGH_MISSING_THRESHOLD = 0.30

# 推薦模型數量上下限
MIN_RECOMMENDATIONS = 3
MAX_RECOMMENDATIONS = 5


# ============================================================
# 1. 教材模型清單
# ============================================================

# 每個模型的基本資訊：名稱、適用任務、典型適用性（數字越大越典型，用於同分排序）、
# 可解釋性（數字越大越容易解釋，用於同分排序）、注意事項
MODEL_CATALOG = {
    # ---- 迴歸 ----
    "線性迴歸": {
        "tasks": ["regression"],
        "typicality": 3,
        "interpretability": 5,
        "notes": "需標準化數值特徵；類別需先編碼；作為基準模型",
    },
    "SVR": {
        "tasks": ["regression"],
        "typicality": 3,
        "interpretability": 2,
        "notes": "需標準化；樣本數大時訓練較慢",
    },
    "隨機森林（迴歸）": {
        "tasks": ["regression"],
        "typicality": 4,
        "interpretability": 3,
        "notes": "類別需先編碼；可用特徵重要性輔助解釋",
    },
    "XGBoost（迴歸）": {
        "tasks": ["regression"],
        "typicality": 4,
        "interpretability": 2,
        "notes": "類別需先編碼；需注意過擬合，建議搭配驗證集",
    },
    "LightGBM（迴歸）": {
        "tasks": ["regression"],
        "typicality": 4,
        "interpretability": 2,
        "notes": "類別需先編碼；樣本數大時訓練快",
    },

    # ---- 分類 ----
    "邏輯迴歸": {
        "tasks": ["classification"],
        "typicality": 3,
        "interpretability": 5,
        "notes": "需標準化數值特徵；作為分類基準模型",
    },
    "SVC": {
        "tasks": ["classification"],
        "typicality": 3,
        "interpretability": 2,
        "notes": "需標準化；樣本數大時訓練較慢",
    },
    "Naive Bayes": {
        "tasks": ["classification"],
        "typicality": 2,
        "interpretability": 4,
        "notes": "假設特徵間獨立；依特徵型態選 Gaussian 或 Multinomial",
    },
    "隨機森林（分類）": {
        "tasks": ["classification"],
        "typicality": 4,
        "interpretability": 3,
        "notes": "類別需先編碼；不平衡時建議搭配 class_weight 與 F1 評估",
    },
    "XGBoost（分類）": {
        "tasks": ["classification"],
        "typicality": 4,
        "interpretability": 2,
        "notes": "類別需先編碼；不平衡時可調整 scale_pos_weight",
    },
    "LightGBM（分類）": {
        "tasks": ["classification"],
        "typicality": 4,
        "interpretability": 2,
        "notes": "類別需先編碼；不平衡時可調整 class_weight",
    },
    "CatBoost（分類）": {
        "tasks": ["classification"],
        "typicality": 4,
        "interpretability": 2,
        "notes": "類別需先編碼；可用 auto_class_weights 處理不平衡；需另行安裝 catboost",
    },

    # ---- 分群（無 Target）----
    "K-Means": {
        "tasks": ["clustering"],
        "typicality": 4,
        "interpretability": 4,
        "notes": "需標準化數值特徵；群數需事先設定，可用側影法或 Elbow Method 輔助",
    },
    "階層式分群": {
        "tasks": ["clustering"],
        "typicality": 3,
        "interpretability": 4,
        "notes": "樣本數大時計算量大；可用樹狀圖判斷群數",
    },
    "DBSCAN": {
        "tasks": ["clustering"],
        "typicality": 3,
        "interpretability": 3,
        "notes": "需標準化；對半徑與最少樣本數敏感；可辨識離群值",
    },
}


# ============================================================
# 4. 互動選擇
# ============================================================

def interactive_setup(df, preset_target=None):
    """互動選擇 Target、Task Type、ID 欄位與疑似 Leakage 欄位；preset_target 有值時沿用不再問。"""
    columns = list(df.columns)
    task_options = [
        "分類（classification）",
        "迴歸（regression）",
        "分群（clustering，無 Target）",
    ]
    task_choice = ask_choice("請選擇任務類型：", task_options)
    task_map = {
        task_options[0]: "classification",
        task_options[1]: "regression",
        task_options[2]: "clustering",
    }
    task_type = task_map[task_choice]

    if task_type == "clustering":
        target = None
        print("分群不需要 Target；未排除的欄位都會作為分群特徵。")
    elif preset_target is not None:
        target = preset_target
        print(f"Target 沿用共用設定：{target}")
    else:
        target = ask_choice("請選擇預測目標 Target（Y）欄位：", columns)

    feature_pool = [c for c in columns if c != target] if target is not None else columns
    id_cols = ask_multi_choice("請選擇 ID 欄位（可多選，這些欄位不作為特徵）：", feature_pool)

    remaining = [c for c in feature_pool if c not in id_cols]
    leakage_cols = ask_multi_choice(
        "請選擇疑似 Data Leakage 欄位（可多選，這些欄位會排除於特徵之外）：",
        remaining,
    )

    return {
        "target": target,
        "task_type": task_type,
        "id_cols": id_cols,
        "leakage_cols": leakage_cols,
    }


# ============================================================
# 5. 資料準備度檢查
# ============================================================

def check_setup_validity(setup, report):
    """檢查互動選擇的合法性，回傳是否可繼續。"""
    section(report, "【0. 使用者設定確認】")

    target_label = setup.get("target")
    if target_label is None:
        target_label = "無（分群）"
    rows = [
        ["Target 欄位", target_label],
        ["Task Type", setup["task_type"]],
        ["ID 欄位", ", ".join(setup["id_cols"]) if setup["id_cols"] else "無"],
        ["疑似 Leakage 欄位", ", ".join(setup["leakage_cols"]) if setup["leakage_cols"] else "無"],
    ]
    report.write(format_table(["項目", "內容"], rows, ["left", "left"]))

    if setup.get("target") is not None and setup["target"] in setup["id_cols"]:
        report.write("錯誤：Target 不可同時設為 ID 欄位。")
        return False
    if setup.get("target") is not None and setup["target"] in setup["leakage_cols"]:
        report.write("錯誤：Target 不可同時設為 Leakage 欄位。")
        return False
    overlap = set(setup["id_cols"]) & set(setup["leakage_cols"])
    if overlap:
        report.write(f"錯誤：下列欄位不可同時為 ID 與 Leakage：{sorted(overlap)}")
        return False
    return True


def check_target(df, setup, report):
    """檢查 Target 的缺失、類別數與分布（分群任務略過）。"""
    section(report, "【1. Target 檢查】")

    if setup["task_type"] == "clustering":
        report.write("說明：分群任務無 Target，略過 Target 檢查。")
        return None

    target = setup["target"]
    series = df[target]
    total = len(df)
    missing = int(series.isna().sum())
    missing_rate = safe_percent(missing, total)

    report.write(f"Target 欄位：{target}")
    report.write(f"Target 缺失：{missing:,} 筆（{missing_rate:.2f}%）")
    if missing > 0:
        report.write("提醒：Target 缺失的列將於建模時被排除，請確認是否影響樣本數。")

    y = series.dropna()
    unique_count = int(y.nunique())
    report.write(f"Target 不同值數量：{unique_count:,}")

    if setup["task_type"] == "classification":
        if unique_count < 2:
            report.write("錯誤：分類任務至少需要兩個類別，無法建模。")
            return {"valid": False, "unique_count": unique_count}

        counts = y.value_counts()
        rows = []
        for value, count in counts.items():
            rows.append([
                str(value),
                f"{int(count):,}",
                f"{safe_percent(int(count), len(y)):.2f}%",
            ])
        report.write(
            format_table(
                ["類別", "樣本數", "比例"],
                rows,
                ["left", "right", "right"],
            )
        )

        if unique_count > 20:
            report.write("提醒：Target 類別數量很多，請確認是否適合分類任務。")

        imbalance_ratio = counts.iloc[0] / counts.iloc[-1] if counts.iloc[-1] > 0 else np.inf
        return {
            "valid": True,
            "unique_count": unique_count,
            "imbalance_ratio": float(imbalance_ratio),
            "counts": counts,
        }

    # regression
    if not pd.api.types.is_numeric_dtype(y):
        report.write("錯誤：迴歸任務的 Target 必須為數值型態，請確認任務類型或 Target 選擇。")
        return {"valid": False, "unique_count": unique_count}

    desc = y.describe()
    rows = [
        ["平均數", f"{desc['mean']:.4f}"],
        ["標準差", f"{desc['std']:.4f}"],
        ["最小值", f"{desc['min']:.4f}"],
        ["中位數", f"{desc['50%']:.4f}"],
        ["最大值", f"{desc['max']:.4f}"],
    ]
    report.write(format_table(["統計量", "數值"], rows, ["left", "right"]))
    return {"valid": True, "unique_count": unique_count}


def build_feature_frame(df, setup):
    """排除 ID、Leakage 與 Target 後，取得特徵欄位。"""
    excluded = set(setup.get("id_cols", [])) | set(setup.get("leakage_cols", []))
    if setup.get("target") is not None:
        excluded.add(setup["target"])
    feature_cols = [c for c in df.columns if c not in excluded]
    return feature_cols


def summarize_features(df, feature_cols, report):
    """統計特徵的數值、類別、日期與高缺失情況。"""
    section(report, "【2. 特徵條件摘要】")

    if not feature_cols:
        report.write("錯誤：排除 Target、ID、Leakage 後，沒有可用的特徵欄位。")
        return None

    feature_df = df[feature_cols]
    date_cols = [c for c in feature_cols if is_datetime_like(df[c])]
    constant_cols = [c for c in feature_cols if df[c].nunique(dropna=True) <= 1]
    unusable_cols = set(date_cols) | set(constant_cols)
    category_cols = [c for c in get_category_columns(feature_df) if c not in unusable_cols]
    numeric_cols = [c for c in get_numeric_columns(feature_df, category_cols)
                    if c not in unusable_cols]

    # 類別欄位基數
    category_cardinality = {c: int(df[c].nunique(dropna=True)) for c in category_cols}
    high_card_cols = [c for c, n in category_cardinality.items() if n > HIGH_CARDINALITY_LIMIT]

    # 高缺失欄位
    missing_rate = feature_df.isna().mean()
    high_missing_cols = [c for c in feature_cols if missing_rate[c] >= HIGH_MISSING_THRESHOLD]

    # 常數欄位（無變異）
    rows = [
        ["可用特徵欄位數", f"{len(feature_cols):,}"],
        ["數值特徵欄位數", f"{len(numeric_cols):,}"],
        ["類別特徵欄位數", f"{len(category_cols):,}"],
        ["日期特徵欄位數", f"{len(date_cols):,}"],
        [f"高基數類別欄位（> {HIGH_CARDINALITY_LIMIT} 類）", f"{len(high_card_cols):,}"],
        [f"高缺失欄位（>= {HIGH_MISSING_THRESHOLD:.0%}）", f"{len(high_missing_cols):,}"],
        ["常數欄位（無變異）", f"{len(constant_cols):,}"],
    ]
    report.write(format_table(["項目", "數量"], rows, ["left", "right"]))

    if high_card_cols:
        report.write("\n高基數類別欄位：")
        for c in high_card_cols:
            report.write(f"  - {c}：{category_cardinality[c]:,} 類")
    if high_missing_cols:
        report.write("\n高缺失欄位（建議先評估是否保留）：")
        for c in high_missing_cols:
            report.write(f"  - {c}：缺失 {missing_rate[c] * 100:.2f}%")
    if constant_cols:
        report.write("\n常數欄位（建議排除）：")
        for c in constant_cols:
            report.write(f"  - {c}")

    return {
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "category_cols": category_cols,
        "date_cols": date_cols,
        "category_cardinality": category_cardinality,
        "high_card_cols": high_card_cols,
        "high_missing_cols": high_missing_cols,
        "constant_cols": constant_cols,
        "n_features": len(feature_cols),
        "n_numeric": len(numeric_cols),
        "n_category": len(category_cols),
        "n_high_card": len(high_card_cols),
    }


# ============================================================
# 6. 模型推薦（規則比對與排序，列出命中規則）
# ============================================================

def build_conditions(df, setup, target_info, feature_info):
    """
    整理資料條件，供規則比對使用。
    所有條件皆由資料或使用者設定直接取得，不做主觀假設。
    """
    n_rows = len(df)
    task = setup["task_type"]

    conditions = {
        "task": task,
        "n_rows": n_rows,
        "small_sample": n_rows < SMALL_SAMPLE_THRESHOLD,
        "n_features": feature_info["n_features"] if feature_info else 0,
        "n_numeric": feature_info["n_numeric"] if feature_info else 0,
        "n_category": feature_info["n_category"] if feature_info else 0,
        "n_date": len(feature_info["date_cols"]) if feature_info else 0,
        "n_high_missing": len(feature_info["high_missing_cols"]) if feature_info else 0,
        "has_high_missing": bool(feature_info and feature_info["high_missing_cols"]),
        "has_model_features": bool(
            feature_info and (feature_info["n_numeric"] or feature_info["n_category"])
        ),
        "has_high_card": feature_info["n_high_card"] > 0 if feature_info else False,
        "imbalanced": False,
        "imbalance_ratio": None,
        "has_categorical_dominant": (
            feature_info["n_category"] >= feature_info["n_numeric"]
            if feature_info else False
        ),
    }

    if task == "classification" and target_info and target_info.get("valid"):
        ratio = target_info.get("imbalance_ratio", 1.0)
        conditions["imbalance_ratio"] = ratio
        conditions["imbalanced"] = ratio >= IMBALANCE_RATIO_LIMIT

    return conditions


def score_model(model_name, info, conditions):
    """
    依規則計算一個模型的命中規則列表。
    每條命中規則為 (規則描述, 權重)。
    回傳：命中規則列表（含描述與權重）。
    """
    hits = []
    n_rows = conditions["n_rows"]
    task = conditions["task"]

    # 規則一：任務類型必須符合（不符合的模型直接排除，不列入命中）
    if task not in info["tasks"]:
        return None

    if not conditions["has_model_features"]:
        return None

    if conditions["has_high_missing"]:
        hits.append((
            f"有 {conditions['n_high_missing']} 個高缺失特徵，需先評估補值或排除",
            0,
        ))
    if conditions["has_high_card"]:
        hits.append((
            "高基數類別仍需先編碼，可能大幅增加特徵數；不視為模型優勢",
            0,
        ))
    if conditions["n_date"]:
        hits.append((
            f"有 {conditions['n_date']} 個日期特徵，需先轉換或衍生時間特徵",
            0,
        ))

    # 規則二：依任務與資料條件命中規則
    if task == "regression":
        if model_name == "線性迴歸":
            if conditions["n_numeric"] >= conditions["n_category"]:
                hits.append(("數值特徵為主，線性關係可作為基準", 2))
            if conditions["small_sample"]:
                hits.append((f"樣本數 {n_rows:,} < {SMALL_SAMPLE_THRESHOLD}，線性模型較不易過擬合", 2))
            hits.append(("需要可解釋係數時，線性迴歸最直接", 1))

        elif model_name == "SVR":
            if conditions["n_numeric"] >= conditions["n_category"]:
                hits.append(("數值特徵為主，適合核函數方法", 1))
            if not conditions["small_sample"]:
                hits.append((f"樣本數 {n_rows:,} >= {SMALL_SAMPLE_THRESHOLD}，訓練時間需注意", -1))

        elif model_name in ("隨機森林（迴歸）", "XGBoost（迴歸）", "LightGBM（迴歸）"):
            hits.append(("樹模型可處理非線性關係，適合表格資料", 2))
            if not conditions["small_sample"]:
                hits.append((f"樣本數 {n_rows:,} >= {SMALL_SAMPLE_THRESHOLD}，樹模型可充分學習", 1))
            if model_name == "LightGBM（迴歸）" and not conditions["small_sample"]:
                hits.append(("樣本數較大時，LightGBM 訓練速度較快", 1))

    elif task == "classification":
        if model_name == "邏輯迴歸":
            if conditions["n_numeric"] >= conditions["n_category"]:
                hits.append(("數值特徵為主，線性基準模型可快速建立", 2))
            hits.append(("需要可解釋係數時，邏輯迴歸最直接", 1))
            if conditions["imbalanced"]:
                hits.append(("不平衡時可搭配 class_weight 使用", 1))

        elif model_name == "SVC":
            if conditions["n_numeric"] >= conditions["n_category"]:
                hits.append(("數值特徵為主，適合核函數分類", 1))
            if not conditions["small_sample"]:
                hits.append((f"樣本數 {n_rows:,} >= {SMALL_SAMPLE_THRESHOLD}，訓練時間需注意", -1))

        elif model_name == "Naive Bayes":
            if conditions["has_categorical_dominant"]:
                hits.append(("類別特徵為主，可依型態選 Multinomial / Categorical", 2))
            if conditions["small_sample"]:
                hits.append((f"樣本數 {n_rows:,} < {SMALL_SAMPLE_THRESHOLD}，機率估計簡單且穩定", 1))
            hits.append(("假設特徵獨立，實際資料未必成立，應與其他模型比較", -1))

        elif model_name in ("隨機森林（分類）", "XGBoost（分類）", "LightGBM（分類）", "CatBoost（分類）"):
            hits.append(("樹模型可處理非線性關係，適合表格資料", 2))
            if conditions["imbalanced"]:
                hits.append((f"不平衡比例 {conditions['imbalance_ratio']:.2f} >= {IMBALANCE_RATIO_LIMIT}，樹模型可搭配權重處理", 1))
            if not conditions["small_sample"]:
                hits.append((f"樣本數 {n_rows:,} >= {SMALL_SAMPLE_THRESHOLD}，樹模型可充分學習", 1))
            if model_name == "LightGBM（分類）" and not conditions["small_sample"]:
                hits.append(("樣本數較大時，LightGBM 訓練速度較快", 1))

    elif task == "clustering":
        if model_name == "K-Means":
            if conditions["n_numeric"] >= conditions["n_category"]:
                hits.append(("數值特徵為主，K-Means 適用", 2))
            hits.append(("群數可用側影法或 Elbow Method 判斷", 1))
            if conditions["has_high_card"]:
                hits.append(("含高基數類別欄位，K-Means 對類別處理較弱", -1))

        elif model_name == "階層式分群":
            if conditions["small_sample"]:
                hits.append((f"樣本數 {n_rows:,} < {SMALL_SAMPLE_THRESHOLD}，計算量可接受", 2))
            else:
                hits.append((f"樣本數 {n_rows:,} >= {SMALL_SAMPLE_THRESHOLD}，計算量較大", -1))
            hits.append(("可用樹狀圖觀察群數，適合探索性分析", 1))

        elif model_name == "DBSCAN":
            hits.append(("可辨識非球形群與離群值，不需事先指定群數", 1))
            if conditions["has_high_card"]:
                hits.append(("含高基數類別欄位，距離計算需先處理", -1))
            hits.append(("對半徑與最少樣本數參數敏感", -1))

    # 規則三：若無任何命中規則，仍保留（以典型適用性補位）
    if not hits:
        hits.append(("符合任務類型，依典型適用性列入", 0))

    return hits


def recommend_models(conditions):
    """
    對所有符合任務類型的模型計分，依下列優先順序排序：
    1. 正向命中規則的權重總和（越高越前）
    2. 命中規則數量（越多越前）
    3. 典型適用性（typicality，越高越前）
    4. 可解釋性（interpretability，越高越前）
    回傳排序後的推薦列表（最多 MAX_RECOMMENDATIONS，至少 MIN_RECOMMENDATIONS）。
    """
    candidates = []
    for model_name, info in MODEL_CATALOG.items():
        hits = score_model(model_name, info, conditions)
        if hits is None:
            continue
        score = sum(w for _, w in hits)
        candidates.append({
            "name": model_name,
            "info": info,
            "hits": hits,
            "score": score,
            "hit_count": len([h for h in hits if h[1] > 0]),
        })

    candidates.sort(
        key=lambda x: (
            -x["score"],
            -x["hit_count"],
            -x["info"]["typicality"],
            -x["info"]["interpretability"],
        )
    )

    # 取前 MAX_RECOMMENDATIONS 個；若候選不足 MIN_RECOMMENDATIONS，則全數列出
    top_n = min(MAX_RECOMMENDATIONS, len(candidates))
    if top_n < MIN_RECOMMENDATIONS:
        top_n = len(candidates)
    return candidates[:top_n]


def print_recommendations(recommendations, conditions, report):
    section(report, "【3. 模型推薦（依規則排序，列出命中規則）】")

    if not recommendations:
        if not conditions["has_model_features"]:
            report.write("目前沒有可直接建模的數值或類別特徵。請保留有效特徵；若資料只有日期欄位，先轉換或衍生時間特徵，再重新檢查。")
        else:
            report.write("診斷結果：目前任務類型下沒有可推薦的教材模型。")
        return

    report.write(
        f"說明：依任務類型「{conditions['task']}」比對教材模型，"
        f"共推薦 {len(recommendations)} 種（至少 {MIN_RECOMMENDATIONS}、最多 {MAX_RECOMMENDATIONS} 種）。"
    )
    report.write("排序為建議順序，不代表最佳模型；最終以 Part 3 的實際準確率比較為準。")

    for rank, rec in enumerate(recommendations, start=1):
        report.write(f"\n第 {rank} 名：{rec['name']}")
        report.write(f"  排序分數：{rec['score']}（正向命中 {rec['hit_count']} 條）")
        report.write("  命中規則與資料提醒：")
        for idx, (desc, weight) in enumerate(rec["hits"], start=1):
            sign = "+" if weight > 0 else ("" if weight == 0 else "")
            report.write(f"    {idx}. [{sign}{weight}] {desc}")
        report.write(f"  注意事項：{rec['info']['notes']}")


# ============================================================
# 7. 整體準備度摘要
# ============================================================

def print_readiness_summary(df, setup, target_info, feature_info, report):
    section(report, "【4. 整體準備度摘要】")

    issues = []
    if setup["task_type"] != "clustering" and target_info and not target_info.get("valid", True):
        issues.append("Target 不符合任務類型要求")
    if feature_info is None:
        issues.append("沒有可用特徵欄位")
    elif not feature_info["n_numeric"] and not feature_info["n_category"]:
        issues.append("沒有可直接建模的數值或類別特徵")
    if feature_info and feature_info["n_high_card"] > 0:
        issues.append(f"存在 {feature_info['n_high_card']} 個高基數類別欄位")
    if feature_info and feature_info["high_missing_cols"]:
        issues.append(f"存在 {len(feature_info['high_missing_cols'])} 個高缺失欄位")
    if feature_info and feature_info["constant_cols"]:
        issues.append(f"存在 {len(feature_info['constant_cols'])} 個常數欄位")
    if setup["task_type"] == "classification" and target_info and target_info.get("imbalanced"):
        issues.append("Target 類別不平衡")
    if len(df) < SMALL_SAMPLE_THRESHOLD:
        issues.append(f"樣本數 {len(df):,} 低於小樣本門檻 {SMALL_SAMPLE_THRESHOLD:,}")

    if issues:
        report.write("需要留意的項目：")
        for item in issues:
            report.write(f"  - {item}")
        report.write("提醒：以上項目不代表無法建模，但建議先依說明評估與處理。")
    else:
        report.write("未發現明顯的建模阻礙，可進入模型比較階段（Part 3）。")


def print_global_notes(report):
    section(report, "【5. 共通注意事項】")
    notes = [
        ["1", "本程式不清洗資料、不訓練模型、不比較準確率。"],
        ["2", "推薦排序為建議順序，不代表最佳模型。"],
        ["3", "需要標準化的模型（線性、SVR、SVC、邏輯迴歸、K-Means 等）請於建模前處理。"],
        ["4", "類別欄位需依模型需求編碼，編碼器應只在訓練集 fit。"],
        ["5", "最終模型選擇請以 Part 3 的實際準確率與誤差比較為準。"],
    ]
    report.write(format_table(["#", "說明"], notes, ["right", "left"]))


# ============================================================
# 8. 主流程
# ============================================================

def run_ml_readiness(df, setup, report):
    """
    Part 2 分析核心（不含問答）。setup 由呼叫端提供（問答或共用設定）。
    回傳 dict：ok（是否可繼續）、message、target_info、feature_info、conditions、recommendations。
    """
    if not check_setup_validity(setup, report):
        return {"ok": False, "message": "\n設定有誤，請重新執行程式。"}

    target_info = check_target(df, setup, report)
    if target_info is not None and not target_info.get("valid", True):
        return {"ok": False, "message": "\nTarget 不符合任務要求，已停止後續推薦。",
                "target_info": target_info}

    feature_cols = build_feature_frame(df, setup)
    feature_info = summarize_features(df, feature_cols, report)

    conditions = build_conditions(df, setup, target_info, feature_info)
    recommendations = recommend_models(conditions)
    print_recommendations(recommendations, conditions, report)

    print_readiness_summary(df, setup, target_info, feature_info, report)
    print_global_notes(report)

    can_model = conditions["has_model_features"]
    message = "" if can_model else "沒有可直接建模的數值或類別特徵。"

    return {
        "ok": can_model, "message": message,
        "target_info": target_info,
        "feature_info": feature_info,
        "conditions": conditions,
        "recommendations": recommendations,
    }


def main():
    state = load_state()
    gate = step_gate("Part 2 ML 準備度檢查（可選）")
    if gate == "quit":
        print("已結束流程。")
        return
    if gate == "skip":
        print("已跳過 Part 2，輸入檔維持不變。")
        return

    input_path = choose_input(state)
    out_dir = output_dir(dataset_stem(input_path), STEP_NAME)
    report_path = out_dir / REPORT_FILENAME
    report = ReportWriter(report_path)

    try:
        report.write("正在載入資料……")
        df = load_data(input_path)

        if df.empty or df.shape[1] == 0:
            report.write("錯誤：資料為空或沒有欄位，無法進行檢查。")
            return

        section(report, "ML Readiness Check（Part 2 - 模型推薦版）")
        report.write(
            format_table(
                ["項目", "內容"],
                [
                    ["資料檔案", Path(input_path).name],
                    ["檢查時間", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
                    ["資料筆數", f"{len(df):,}"],
                    ["欄位數量", f"{df.shape[1]:,}"],
                ],
                ["left", "left"],
            )
        )

        saved = saved_setup(state, list(df.columns))
        complete = saved is not None and all(
            k in saved for k in ("task_type", "id_cols", "leakage_cols"))
        if complete and ask_reuse_setup(saved):
            setup = {k: saved[k] for k in ("target", "task_type", "id_cols", "leakage_cols")}
            report.write(f"已沿用共用設定（來源：{saved.get('set_by')}）。")
        else:
            preset = saved["target"] if (saved is not None and not complete) else None
            setup = interactive_setup(df, preset_target=preset)
        save_setup(state, setup, STEP_NAME)

        result = run_ml_readiness(df, setup, report)
        if not result["ok"]:
            report.write(result["message"])
            return

        report.write(f"\nTXT 報告已輸出：{report_path.resolve()}")
        record_step(state, STEP_NAME, report_path, note=f"輸入：{Path(input_path).name}")

    except Exception as error:
        report.write("\n程式執行時發生錯誤：")
        report.write(f"{type(error).__name__}: {error}")
        raise

    finally:
        report.close()


if __name__ == "__main__":
    main()
