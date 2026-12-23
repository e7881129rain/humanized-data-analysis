"""
Part 0b — Standardization（切分後的標準化與編碼）
用途：依講義的順序，在切分訓練與測試資料後，逐欄選擇數值轉換與縮放方式，
      並只用訓練集計算參數，再套用到測試集。產出訓練檔、測試檔、參數與紀錄。

流程與設計原則
1. 順序：先切分 → 只用訓練集計算參數 → 套用到測試集（避免資料洩漏）。
2. 數值欄位：逐欄選擇「轉換」（ln、平方根、倒數）與「縮放」（Z 分數、最小-最大、
   0.1–0.9、0.2–0.8、X÷最大值）。
3. 類別欄位：依講義先轉為虛擬變數（One-Hot）；訓練集沒出現的類別，測試集全為 0 並計數。
4. 二元欄位（只有兩個值）、日期欄位、高基數類別（超過 20 類）不做轉換，原樣保留並於紀錄中說明。
5. Target 不參與任何轉換與縮放。
6. 所有選擇寫入 JSON，可重播；重播時會檢查參數是否與原始計算一致。
7. 不做模型推薦、不訓練模型。

需與 common.py 放在同一資料夾。
必要套件：
    python -m pip install pandas numpy scikit-learn
"""

import json
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from common import suggest_excluded_columns, text_columns_to_review, ask_multi_choice_default
from sklearn.model_selection import train_test_split, GroupShuffleSplit

from common import (
    ReportWriter, load_data, format_table, section,
    is_datetime_like, ask_choice, ask_multi_choice,
    load_state, save_state, record_step, choose_input, step_gate, dataset_stem, output_dir,
    saved_setup, save_setup, ask_reuse_setup,
)


# ============================================================
# 0. 使用者設定
# ============================================================

STEP_NAME = "part_b"   # 輸出位置：outputs/<資料名>/part_b/
LOG_FILENAME = "standardization_log.txt"
PARAMS_FILENAME = "standardization_params.json"

RANDOM_STATE = 42

# 切分比例（講義示範 7:3 或 3:1；3:1 多半為筆誤，這裡提供常用的 8:2 與 7:3）
SPLIT_OPTIONS = {
    "8:2（測試集 20%）": 0.2,
    "7:3（測試集 30%）": 0.3,
}

# 講義規定：取 ln 時若原始值為 0，改為 0.0001
ZERO_REPLACEMENT = 0.0001

# 切分方式
SPLIT_METHOD_OPTIONS = [
    ("隨機切分（分類時依 Target 分層抽樣）", "random"),
    ("依群組切分（同一群組不跨訓練/測試，如同一個體多次紀錄）", "group"),
    ("依時間切分：依比例（時間較早者為訓練、較晚者為測試）", "time_ratio"),
    ("依時間切分：依截止點（時間早於截止點者為訓練，其餘為測試）", "time_cutoff"),
]
SPLIT_METHOD_LABEL = {m: lbl for lbl, m in SPLIT_METHOD_OPTIONS}

# 類別不平衡處理（僅作用於訓練集，測試集保持原樣；僅分類任務）
IMBALANCE_OPTIONS = [
    ("不處理", "none"),
    ("隨機過採樣（少數類複製，僅訓練集）", "over"),
    ("隨機欠採樣（多數類刪除，僅訓練集）", "under"),
]
IMBALANCE_LABEL = {"over": "隨機過採樣", "under": "隨機欠採樣"}

# 類別欄位的唯一值上限，超過者不做 One-Hot，原樣保留
CATEGORY_MAX_UNIQUE = 20

TRANSFORM_OPTIONS = [
    ("不轉換", "none"),
    ("取自然對數 ln（0 以 0.0001 取代，需無負值）", "log"),
    ("取平方根（需無負值）", "sqrt"),
    ("取倒數 1/x（0 以 0.0001 取代）", "reciprocal"),
]

SCALE_RANGES = {
    "minmax": (0.0, 1.0),
    "minmax_0.1_0.9": (0.1, 0.9),
    "minmax_0.2_0.8": (0.2, 0.8),
}

SCALE_OPTIONS = [
    ("不縮放｜適用：決策樹、隨機森林、XGBoost、LightGBM（樹模型不受縮放影響）", "none"),
    ("Z 分數｜適用：線性迴歸、邏輯迴歸、SVM、SVR、K-Means（最常用的預設）", "zscore"),
    ("最小-最大縮放至 0 到 1｜適用：神經網路；注意離群值會壓縮其他值的範圍", "minmax"),
    ("最小-最大縮放至 0.1 到 0.9｜適用：希望值遠離邊界，測試集可能超出訓練範圍時", "minmax_0.1_0.9"),
    ("最小-最大縮放至 0.2 到 0.8｜適用：同上，邊界緩衝較大", "minmax_0.2_0.8"),
    ("X ÷ 訓練集最大值｜適用：原始值皆為正，且要保留相對比例時", "divmax"),
]

SCALE_ADVICE = (
    "縮放方式說明：選擇時請依之後要用的模型決定。\n"
    "  - 樹模型不需要縮放；若會同時比較線性與樹模型，可統一用 Z 分數。\n"
    "  - 離群值應先在 Part 0 處理，否則最小-最大縮放的範圍會被極端值主導。\n"
    "  - 0.1–0.9、0.2–0.8 不是理論上較優的方式，只是讓值遠離邊界。"
)


# ============================================================
# 1. 欄位分類
# ============================================================

def is_text_column(series):
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def classify_columns(df, target):
    """
    將欄位分為四類：
    - numeric：要逐欄選擇轉換與縮放
    - categorical：轉為虛擬變數
    - passthrough：原樣保留（Target、二元欄位、日期、高基數類別）
    """
    numeric, categorical, passthrough = [], [], []
    notes = []
    for col in df.columns:
        s = df[col]
        if col == target:
            passthrough.append(col)
            notes.append((col, "Target，不參與任何轉換"))
            continue
        if s.dropna().nunique() <= 1:
            passthrough.append(col)
            notes.append((col, "常數欄位（只有一個值，無資訊量），不輸出"))
            continue
        if pd.api.types.is_bool_dtype(s):
            passthrough.append(col)
            notes.append((col, "布林欄位，原樣保留"))
            continue
        if pd.api.types.is_numeric_dtype(s):
            if s.dropna().nunique() <= 2:
                passthrough.append(col)
                notes.append((col, "二元數值欄位，原樣保留（不縮放）"))
            else:
                numeric.append(col)
            continue
        if is_datetime_like(s):
            passthrough.append(col)
            notes.append((col, "日期欄位，原樣保留（請先由 Part 0 轉為日期並自行衍生特徵）"))
            continue
        if is_text_column(s):
            n_unique = int(s.dropna().nunique())
            if n_unique <= CATEGORY_MAX_UNIQUE:
                categorical.append(col)
                notes.append((col, f"類別欄位（{n_unique} 類），轉為虛擬變數"))
            else:
                passthrough.append(col)
                notes.append((col, f"高基數類別（{n_unique} 類 > {CATEGORY_MAX_UNIQUE}），原樣保留"))
            continue
        passthrough.append(col)
        notes.append((col, "其他型態，原樣保留"))
    return numeric, categorical, passthrough, notes


def parse_time(series):
    """
    解析時間欄位：數值型直接轉為 float（如 TimeIndex、西元年）；
    其他型態以 pd.to_datetime 解析，無法解析者為 NaN。
    """
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(series, errors="coerce")


def parse_time_value(text, series):
    """將使用者輸入的截止點轉為與時間欄位相同的型態；無法解析回傳 None。"""
    if pd.api.types.is_numeric_dtype(series):
        try:
            return float(text)
        except ValueError:
            return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = pd.to_datetime(str(text).strip(), errors="coerce")
    return None if pd.isna(value) else value


def exclude_time_column(numeric, categorical, time_col):
    """時間欄位只用於切分，不作為特徵，原樣保留於輸出檔。"""
    if time_col is None:
        return numeric, categorical
    return ([c for c in numeric if c != time_col],
            [c for c in categorical if c != time_col])


def transform_allowed(series, method):
    """依資料範圍判斷轉換是否可用（例如含負值時不可取對數或平方根）。"""
    s = series.dropna()
    if method in ("log", "sqrt"):
        return bool((s >= 0).all())
    return True


# ============================================================
# 2. 數值轉換與縮放
# ============================================================

def transform_values(s, method):
    x = s.astype(float)
    if method in ("log", "reciprocal"):
        x = x.where(x != 0, ZERO_REPLACEMENT)
    if method == "log":
        return np.log(x)
    if method == "sqrt":
        return np.sqrt(x)
    if method == "reciprocal":
        return 1 / x
    return x


def fit_scale(x, method):
    """只用訓練集計算縮放參數。"""
    x = x.dropna()
    if method == "none":
        return {}
    if method == "zscore":
        return {"mean": float(x.mean()), "std": float(x.std(ddof=0))}
    if method in SCALE_RANGES:
        return {"min": float(x.min()), "max": float(x.max())}
    if method == "divmax":
        return {"max": float(x.max())}
    raise ValueError(f"未知的縮放方式：{method}")


def apply_scale(x, method, params):
    if method == "none":
        return x
    if method == "zscore":
        if params["std"] == 0:
            raise ValueError("訓練集標準差為 0，無法做 Z 分數縮放。")
        return (x - params["mean"]) / params["std"]
    if method in SCALE_RANGES:
        lo, hi = SCALE_RANGES[method]
        rng = params["max"] - params["min"]
        if rng == 0:
            return x * 0 + lo
        return lo + (x - params["min"]) * (hi - lo) / rng
    if method == "divmax":
        if params["max"] == 0:
            raise ValueError("訓練集最大值為 0，無法做 X ÷ 最大值。")
        return x / params["max"]
    raise ValueError(f"未知的縮放方式：{method}")


def out_of_range_count(x, method, params):
    """測試集中超出訓練集縮放範圍的筆數（僅適用於有固定範圍的方法）。"""
    x = x.dropna()
    if method in SCALE_RANGES:
        lo, hi = SCALE_RANGES[method]
        return int(((x < lo) | (x > hi)).sum())
    if method == "divmax":
        return int((x > 1).sum())
    return None


# ============================================================
# 3. 互動選擇
# ============================================================

def describe_numeric(s):
    raw = s.dropna().astype(float)
    return {
        "min": float(raw.min()) if len(raw) else np.nan,
        "max": float(raw.max()) if len(raw) else np.nan,
        "skew": float(raw.skew()) if len(raw) >= 3 else np.nan,
        "zeros": int((raw == 0).sum()),
        "negatives": int((raw < 0).sum()),
        "missing": int(s.isna().sum()),
    }


SKEW_OK = 0.5        # |偏態| 低於此值：接近對稱，通常不需要轉換
SKEW_STRONG = 1.0    # |偏態| 高於此值：明顯偏斜，建議考慮轉換
METHOD_NAME = {"none": "不轉換", "log": "取自然對數 ln", "sqrt": "取平方根", "reciprocal": "取倒數"}
def oor_by_transform(tr_s, te_s):
    """測試集中超出訓練集範圍（最小～最大）的筆數，依轉換方式分別計算；不可用的轉換為 None。"""
    out = {}
    for _, m in TRANSFORM_OPTIONS:
        if not transform_allowed(tr_s, m):
            out[m] = None
            continue
        t_tr = transform_values(tr_s, m).dropna()
        t_te = transform_values(te_s, m).dropna()
        if t_tr.empty:
            out[m] = None
            continue
        out[m] = int(((t_te < t_tr.min()) | (t_te > t_tr.max())).sum())
    return out


RARE_CATEGORY_MIN = 10       # 類別筆數低於此值視為稀有（經驗值，待確認）
RARE_CATEGORY_SHARE = 0.01   # 類別占比低於此值視為稀有（經驗值，待確認）


def category_diagnostics(df, tr_df, categorical):
    """類別欄位的稀有類別（資料）：類別數與稀有類別清單，並標示是否在訓練集出現。"""
    out = []
    for col in categorical:
        counts = df[col].astype(str).value_counts()
        n = int(counts.sum())
        train_counts = tr_df[col].astype(str).value_counts()
        rare = [{"category": str(cat), "count": int(cnt),
                 "in_train": bool(train_counts.get(cat, 0) > 0)}
                for cat, cnt in counts.items()
                if cnt < RARE_CATEGORY_MIN or cnt / n < RARE_CATEGORY_SHARE]
        out.append({"column": col, "n_classes": int(len(counts)), "rare": rare})
    return out


def render_category_diagnostics(diags):
    """把稀有類別資料印成表格與提醒（命令列呈現）。"""
    if not diags:
        return
    rows, any_rare = [], False
    for d in diags:
        parts = [f"{r['category']}（{r['count']} 筆" + ("" if r["in_train"] else "，訓練集未出現") + "）"
                 for r in d["rare"]]
        if parts:
            any_rare = True
        rows.append([d["column"], f"{d['n_classes']:,}", "、".join(parts) or "無"])
    print("\n類別欄位的稀有類別（筆數低於 10 或占比低於 1%）：")
    print(format_table(["欄位", "類別數", "稀有類別"], rows, ["left", "right", "left"]))
    if any_rare:
        print("提醒：稀有類別經 One-Hot 後幾乎全為 0，對模型幫助有限；"
              "可考慮在 Part 0 將其合併為「其他」，或保留並留意測試集的表現。"
              "門檻為經驗值，可依資料調整。")


IMBALANCE_WARN_RATIO = 3.0   # 最多數與最少數類別的筆數比達此值，提醒類別不平衡
MINORITY_WARN_COUNT = 10     # 最少數類別筆數低於此值，提醒樣本可能不足


def class_diagnostics(df, target):
    """分類任務的類別分布（資料）：各類別筆數、最多數與最少數的比例、不平衡程度。"""
    counts = df[target].astype(str).value_counts()
    result = {
        "target": target,
        "counts": {str(k): int(v) for k, v in counts.items()},
        "total": int(counts.sum()),
        "ratio": None,
        "level": "single",
        "min_count": int(counts.min()) if len(counts) else 0,
    }
    if len(counts) >= 2:
        ratio = float(counts.max() / counts.min())
        result["ratio"] = ratio
        result["level"] = "imbalanced" if ratio >= IMBALANCE_WARN_RATIO else "balanced"
    return result


def render_class_diagnostics(diag):
    """把類別分布資料印成表格與提醒（命令列呈現）。"""
    total = diag["total"]
    print(f"\n類別分布（Target：{diag['target']}）：")
    print(format_table(
        ["類別", "筆數", "比例"],
        [[k, f"{v:,}", f"{v / total:.1%}"] for k, v in diag["counts"].items()],
        ["left", "right", "right"]))
    if diag["level"] == "imbalanced":
        print(f"提醒：最多數類別是最少數類別的 {diag['ratio']:,.1f} 倍，類別不平衡明顯。"
              "「不平衡處理」只作用於訓練集，測試集保持原樣；過採樣會複製少數類別的資料。")
    elif diag["level"] == "balanced":
        print(f"類別分布相對平衡（最多數與最少數類別的比為 {diag['ratio']:.1f} 倍）。")
    if diag["level"] != "single" and diag["min_count"] < MINORITY_WARN_COUNT:
        print(f"注意：最少數類別只有 {diag['min_count']} 筆，請確認是否足以代表該類別。")


OUTLIER_MIN_UNIQUE = 11   # 與 Part 1 一致：唯一值少於此數的欄位視為類別編碼，不檢查離群值


def outlier_count(series):
    """IQR 規則的離群值筆數（超出 Q1−1.5×IQR 或 Q3+1.5×IQR）；不適用時回傳 None。"""
    s = series.dropna().astype(float)
    if s.nunique() < OUTLIER_MIN_UNIQUE:
        return None
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0
    return int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())


def transform_preview(series):
    """各轉換方式的偏態預覽（以全部非缺失資料估計，只供判斷；正式參數仍只由訓練集計算）。"""
    rows = []
    for _, m in TRANSFORM_OPTIONS:
        if not transform_allowed(series, m):
            rows.append({"method": m, "skew": None, "allowed": False})
            continue
        t = transform_values(series, m).dropna()
        skew = float(t.skew()) if len(t) >= 3 else None
        rows.append({"method": m, "skew": skew, "allowed": True})
    return rows


def suggest_transform(info, preview_rows):
    """依偏態與預覽給出提示，不替使用者決定。回傳 (建議方式, 說明文字)。"""
    skew = info["skew"]
    if np.isnan(skew):
        return "none", "樣本太少，無法判斷偏態。"
    if abs(skew) < SKEW_OK:
        return "none", f"偏態 {skew:.2f}，接近對稱，通常不需要轉換。"
    candidates = [r for r in preview_rows
                  if r["allowed"] and r["method"] != "none" and r["skew"] is not None]
    if not candidates:
        return "none", f"偏態 {skew:.2f}，但含負值，無法取對數或平方根。"
    best = min(candidates, key=lambda r: abs(r["skew"]))
    name = METHOD_NAME[best["method"]]
    if abs(best["skew"]) < SKEW_OK or abs(best["skew"]) <= abs(skew) * 0.5:
        return best["method"], (f"偏態 {skew:.2f}；{name}後降為 {best['skew']:.2f}，"
                                "改善明顯，可考慮採用。")
    return "none", (f"偏態 {skew:.2f}；最佳的{name}後仍為 {best['skew']:.2f}，"
                    "改善有限，建議不轉換。")


def ratio_hint(info):
    """最大值與最小值的倍數（全為正值時才有意義），倍數大時提醒數量級差距。"""
    if info["min"] is None or np.isnan(info["min"]) or info["min"] <= 0:
        return ""
    ratio = info["max"] / info["min"]
    if ratio >= 100:
        return f"最大值是最小值的 {ratio:,.0f} 倍，數量級差距大。"
    return ""


def numeric_diagnostics(df, numeric, tr_df, te_df):
    """數值欄位的診斷（資料）：偏態、範圍、離群值、各轉換的偏態預覽、建議與測試集超出範圍筆數。"""
    out = []
    for col in numeric:
        info = describe_numeric(df[col])
        preview = transform_preview(df[col])
        method, text = suggest_transform(info, preview)
        n_out = outlier_count(df[col])
        n_valid = int(df[col].notna().sum())
        out.append({
            "column": col,
            "info": info,
            "preview": preview,
            "suggest_method": method,
            "suggest_text": text,
            "ratio_hint": ratio_hint(info),
            "outliers": n_out,
            "outlier_pct": (n_out / n_valid) if (n_out is not None and n_valid) else None,
            "oor": oor_by_transform(tr_df[col], te_df[col]),
        })
    return out


def render_numeric_summary(diags, no_split=False):
    """數值欄位摘要表與總結提醒（命令列呈現）。"""
    rows, n_suggest = [], 0
    for d in diags:
        info = d["info"]
        if d["suggest_method"] != "none":
            n_suggest += 1
        raw = None if no_split else d["oor"]["none"]
        rows.append([d["column"], f"{info['skew']:.2f}", f"{info['min']:.4g}", f"{info['max']:.4g}",
                     f"{info['zeros']:,}", f"{info['negatives']:,}",
                     "-" if d["outliers"] is None else f"{d['outliers']:,}",
                     "-" if raw is None else f"{raw:,}", METHOD_NAME[d["suggest_method"]]])
    description = ("數值欄位摘要（全體資料偏態、範圍、離群值與建議）："
                   if no_split else "數值欄位摘要（偏態、離群值與建議，供判斷是否轉換）：")
    print(f"\n{description}")
    print(format_table(
        ["欄位", "偏態", "最小", "最大", "0 筆數", "負值筆數", "離群值",
         "測試超出訓練範圍（不適用）" if no_split else "測試超出訓練範圍", "建議轉換"],
        rows, ["left", "right", "right", "right", "right", "right", "right", "right", "left"]))
    if n_suggest:
        print(f"有 {n_suggest} 欄偏態明顯，建議考慮轉換。若選「全部不轉換」，之後仍可改用逐欄設定。")


def render_numeric_card(d):
    """單一數值欄位的說明（命令列呈現）。"""
    col, info = d["column"], d["info"]
    print(f"\n欄位「{col}」：最小 {info['min']:.4g}、最大 {info['max']:.4g}、"
          f"偏態 {info['skew']:.3f}、0 的筆數 {info['zeros']:,}、"
          f"負值筆數 {info['negatives']:,}、缺失 {info['missing']:,}")
    print("  各轉換後的偏態預覽（越接近 0 越對稱）：")
    for r in d["preview"]:
        value = "不可用（含負值）" if not r["allowed"] else (
            "-" if r["skew"] is None else f"{r['skew']:.3f}")
        print(f"    {METHOD_NAME[r['method']]:<14} → {value}")
    print(f"  提示：{d['suggest_text']}")
    if d["ratio_hint"]:
        print(f"  {d['ratio_hint']}")
    if d["oor"] and any(v for v in d["oor"].values() if v):
        names = {"none": "不轉換", "log": "ln", "sqrt": "平方根", "reciprocal": "倒數"}
        text = "、".join(f"{names[m]} {('-' if v is None else f'{v:,}')}" for m, v in d["oor"].items())
        print(f"  測試集超出訓練範圍的筆數（依轉換）：{text}。"
              "若縮放選最小-最大縮放，超出的值會落在 0～1 之外，需特別注意。")
    if d["outliers"]:
        pct = f"（約 {d['outlier_pct']:.1%}）" if d["outlier_pct"] is not None else ""
        print(f"  離群值（IQR 規則）：{d['outliers']:,} 筆{pct}。離群值會拉高偏態，"
              "請先確認是真實極端值還是錯誤資料；Part 0 可處理離群值。")


def interactive_choices(df, preset=None):
    """互動選擇設定；preset 為共用設定（可能只有 target，或完整的 task_type／id_cols／leakage_cols）。"""
    preset = preset or {}
    columns = list(df.columns)
    task_options = ["分類（classification）", "迴歸（regression）", "分群（clustering）"]
    if preset.get("task_type") in ("classification", "regression", "clustering"):
        task_type = preset["task_type"]
        print(f"任務類型沿用共用設定：{task_type}")
    else:
        task = ask_choice("請選擇任務類型（分群不需要 Target，也不切分）：", task_options)
        task_type = {task_options[0]: "classification", task_options[1]: "regression",
                     task_options[2]: "clustering"}[task]

    if task_type == "clustering":
        target = None
        print("分群不需要 Target；未排除的欄位都會作為分群特徵。")
    elif preset.get("target") in columns:
        target = preset["target"]
        print(f"Target 沿用共用設定：{target}")
    else:
        target = ask_choice("請選擇 Target（Y）欄位（此欄位不參與任何轉換）：", columns)

    if task_type == "classification":
        print("\n提醒：分類任務的輸出只適用於 Part4 分類版，Target 必須是類別型欄位。")
    elif task_type == "regression":
        print("\n提醒：迴歸任務的輸出只適用於 Part4 迴歸版，Target 必須是數值欄位，不可用於分類版。")

    if task_type == "clustering":
        split_label, split_method = "不切分", "none"
    else:
        split_label = ask_choice("請選擇訓練與測試的切分比例：", list(SPLIT_OPTIONS.keys()))
        split_lbl = ask_choice("請選擇切分方式：", [lbl for lbl, _ in SPLIT_METHOD_OPTIONS])
        split_method = next(m for lbl, m in SPLIT_METHOD_OPTIONS if lbl == split_lbl)
    time_col, cutoff = None, None
    if split_method not in ("random", "none"):
        time_candidates = [c for c in df.columns if c != target]
        time_col = ask_choice("請選擇時間欄位（用於決定誰是較早、較晚的資料）：", time_candidates)
        parsed = parse_time(df[time_col])
        n_ok = int(parsed.notna().sum())
        print(f"時間欄位「{time_col}」可解析 {n_ok:,} / {len(df):,} 筆，"
              f"範圍 {parsed.min()} ～ {parsed.max()}")
        if n_ok == 0:
            raise ValueError(f"時間欄位「{time_col}」無法解析任何值，請改用其他欄位或切分方式。")
        if split_method == "time_cutoff":
            while True:
                text = input("請輸入截止點（早於此值為訓練，含此值及之後為測試）：").strip()
                value = parse_time_value(text, df[time_col])
                if value is None:
                    print("無法解析，請重新輸入。")
                    continue
                n_tr = int((parsed < value).sum())
                n_te = int((parsed >= value).sum())
                if n_tr == 0 or n_te == 0:
                    print(f"截止點會使某一側沒有資料（訓練 {n_tr:,}、測試 {n_te:,}），請重新輸入。")
                    continue
                cutoff = text
                print(f"訓練 {n_tr:,} 筆、測試 {n_te:,} 筆")
                break

    imbalance = "none"
    if task_type == "classification":
        render_class_diagnostics(class_diagnostics(df, target))
        imb_label = ask_choice("請選擇是否處理類別不平衡（僅作用於訓練集，測試集不變）：",
                               [lbl for lbl, _ in IMBALANCE_OPTIONS])
        imbalance = next(m for lbl, m in IMBALANCE_OPTIONS if lbl == imb_label)

    id_candidates = [c for c in df.columns if c not in (target, time_col)]
    if "id_cols" in preset:
        id_cols = [c for c in list(preset["id_cols"]) + list(preset.get("leakage_cols", []))
                   if c in id_candidates]
        id_cols = list(dict.fromkeys(id_cols))
        print(f"ID／Leakage 欄位沿用共用設定（不作為特徵）：{', '.join(id_cols) or '無'}")
    else:
        suggested_ids, id_reasons = suggest_excluded_columns(df, id_candidates)
        for col, count in text_columns_to_review(
                df, [c for c in id_candidates if c not in suggested_ids]):
            print(f"提醒：字串欄位「{col}」有 {count:,} 種值，若為 ID 或不需要，請在下一步排除（否則會產生大量類別欄位）。")
        id_cols = ask_multi_choice_default(
            "請選擇 ID 欄位（選取者不作為特徵，也不輸出）。系統已先預設排除以下欄位，可自行修改：",
            id_candidates, suggested_ids, id_reasons)

    if split_method == "none":
        idx_tr = np.arange(len(df))
        idx_te = np.array([], dtype=int)
    elif split_method == "random":
        split_size = SPLIT_OPTIONS[split_label]
        strat = df[target].astype(str) if task_type == "classification" else None
        # 分層切分失敗時不默默改用非分層切分（違反規格）；直接說明原因，讓使用者調整。
        try:
            idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=split_size,
                                              random_state=RANDOM_STATE, stratify=strat)
        except ValueError as exc:
            raise ValueError(
                f"無法進行分層切分（{exc}）。請增加少數類別資料、減少類別數，"
                "或調整切分比例後再執行。"
            ) from exc
    else:
        split_size = SPLIT_OPTIONS[split_label]
        idx_tr, idx_te, _ = time_split_indices(
            df, {"time_col": time_col, "split_method": split_method, "cutoff": cutoff}, split_size)
    tr_df, te_df = df.iloc[idx_tr], df.iloc[idx_te]

    numeric, categorical, _, notes = classify_columns(df, target)
    numeric, categorical = exclude_time_column(numeric, categorical, time_col)
    numeric = [c for c in numeric if c not in id_cols]
    categorical = [c for c in categorical if c not in id_cols]
    cat_diags = category_diagnostics(df, tr_df, categorical)
    render_category_diagnostics(cat_diags)
    print("\n欄位分類說明：")
    for col, note in notes:
        print(f"  - {col}：{note}")

    numeric_choices = {}
    scale_method, per_col = "none", False
    if numeric:
        num_diags = numeric_diagnostics(df, numeric, tr_df, te_df)
        diag_by_col = {d["column"]: d for d in num_diags}
        render_numeric_summary(num_diags, no_split=split_method == "none")
        print('\n' + SCALE_ADVICE)
        scale_label = ask_choice("請選擇縮放方式（一次設定，套用到所有數值欄位）：",
                                 [lbl for lbl, _ in SCALE_OPTIONS])
        scale_method = next(m for lbl, m in SCALE_OPTIONS if lbl == scale_label)
        per_col = ask_choice(
            "數值轉換（ln、平方根、倒數）如何設定？",
            ["全部不轉換（建議先用此選項）", "逐欄設定"]) == "逐欄設定"

    for col in numeric:
        if not per_col:
            numeric_choices[col] = {"transform": "none", "scale": scale_method}
            continue
        diag = diag_by_col[col]
        info = diag["info"]
        render_numeric_card(diag)

        allowed_t = [(lbl, m) for lbl, m in TRANSFORM_OPTIONS
                     if transform_allowed(df[col], m)]
        t_label = ask_choice(f"欄位「{col}」的數值轉換：", [lbl for lbl, _ in allowed_t])
        t_method = next(m for lbl, m in allowed_t if lbl == t_label)

        if t_method in ("log", "reciprocal") and info["zeros"] > 0:
            print(f"  提醒：欄位「{col}」有 {info['zeros']:,} 筆 0，會以 {ZERO_REPLACEMENT} 取代後再"
                  f"{'取對數' if t_method == 'log' else '取倒數'}；倒數會產生極大值，"
                  "建議之後檢查縮放結果，必要時改用其他方式。")

        numeric_choices[col] = {"transform": t_method, "scale": scale_method}

    return {
        "source_file": "",
        "target": target,
        "task_type": task_type,
        "split_label": split_label,
        "split_method": split_method,
        "time_col": time_col,
        "cutoff": cutoff,
        "imbalance": imbalance,
        "numeric": numeric_choices,
        "id_cols": id_cols,
        "dropped_constant": [c for c in df.columns
                             if c != target and c != time_col and df[c].dropna().nunique() <= 1],
    }


# ============================================================
# 4. 核心處理（互動與重播共用）
# ============================================================

def resample_train(train_raw, target, method, report=None):
    """只對訓練集做隨機過採樣或欠採樣；測試集不動。回傳新的訓練集。"""
    if method == "none":
        return train_raw
    labels = train_raw[target].astype(str)
    counts = labels.value_counts()
    n_each = int(counts.max() if method == "over" else counts.min())
    parts = []
    for _, grp in train_raw.groupby(labels):
        replace = method == "over" and len(grp) < n_each
        parts.append(grp.sample(n=n_each, replace=replace, random_state=RANDOM_STATE))
    out = pd.concat(parts).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    if report is not None:
        report.write(
            f"不平衡處理（{IMBALANCE_LABEL[method]}）：訓練集由 {len(train_raw):,} 筆調整為 {len(out):,} 筆；"
            f"原各類別筆數 {({k: int(v) for k, v in counts.items()})}，調整後每類 {n_each:,} 筆。測試集未變動。")
    return out


def time_split_indices(df, choices, test_size, report=None):
    """
    依時間欄位切分，回傳 (訓練列索引, 測試列索引, 無法解析的筆數)。
    依比例時會切在完整的時間點上：同一時間點的列（如同一季的多個國家）
    不會一部分進訓練、一部分進測試。
    """
    tc = choices["time_col"]
    parsed = parse_time(df[tc])
    ok = parsed.notna().values
    n_bad = int((~ok).sum())

    if choices["split_method"] == "time_ratio":
        times = parsed.values[ok]
        uniq, counts = np.unique(times, return_counts=True)
        if len(uniq) < 2:
            raise ValueError("時間欄位只有一個時間點，無法依時間切分。")
        target_te = len(times) * test_size
        # 由最晚的時間點往前累加，直到測試筆數接近目標
        k = int(np.searchsorted(np.cumsum(counts[::-1]), target_te))
        k = min(max(k, 0), len(uniq) - 2)          # 確保訓練與測試皆非空
        cut = uniq[len(uniq) - 1 - k]              # 測試集從此時間點開始
        if report is not None:
            n_te = int(counts[len(uniq) - 1 - k:].sum())
            report.write(f"依比例切分：測試集從時間「{cut}」開始（測試 {n_te:,} 筆，"
                         f"目標 {target_te:.0f} 筆；切在完整時間點上）。")
        tr_mask = ok & (parsed < cut).values
        te_mask = ok & (parsed >= cut).values
        idx_tr, idx_te = np.where(tr_mask)[0], np.where(te_mask)[0]
        if len(idx_tr) == 0 or len(idx_te) == 0:
            raise ValueError(f"依比例切分後，訓練 {len(idx_tr):,} 筆、測試 {len(idx_te):,} 筆，"
                             f"時間範圍：{times.min()} 至 {times.max()}。"
                             "資料筆數或時間點太少，請改用其他切分方式或確認資料。")
        return idx_tr, idx_te, n_bad

    # time_cutoff
    cut = parse_time_value(choices["cutoff"], df[tc])
    if cut is None:
        raise ValueError(f"截止點「{choices['cutoff']}」無法解析。")
    tr_mask = ok & (parsed < cut).values
    te_mask = ok & (parsed >= cut).values
    idx_tr, idx_te = np.where(tr_mask)[0], np.where(te_mask)[0]
    if len(idx_tr) == 0 or len(idx_te) == 0:
        t_min, t_max = parsed[ok].min(), parsed[ok].max()
        raise ValueError(
            f"截止點「{choices['cutoff']}」（{cut}）切分後，訓練 {len(idx_tr):,} 筆、"
            f"測試 {len(idx_te):,} 筆。時間欄位範圍：{t_min} 至 {t_max}。"
            "請把截止點設在範圍中間，且截止點兩側都要有資料。")
    return idx_tr, idx_te, n_bad


def standardize(df, choices, report=None):
    df = df.copy().reset_index(drop=True)
    if "_orig_id" not in df.columns:
        df["_orig_id"] = np.arange(len(df))
    target = choices.get("target")
    if target is not None and df[target].isna().any():
        raise ValueError(f"Target「{target}」有缺失值，請先以 Part 0 處理後再執行。")

    method = choices.get("split_method", "random")
    if choices.get("task_type") == "clustering" or method == "none":
        idx_tr = np.arange(len(df))
        idx_te = np.array([], dtype=int)
        n_bad = 0
    elif method == "random":
        test_size = SPLIT_OPTIONS[choices["split_label"]]
        stratify = None
        if choices["task_type"] == "classification":
            counts = df[target].value_counts(dropna=True)
            n_classes = len(counts)
            if n_classes < 2:
                raise ValueError("分類任務的 Target 至少需要 2 個類別，目前只有 1 個。")
            n_test = int(np.ceil(len(df) * test_size))
            n_train = len(df) - n_test
            too_small = counts[counts < 2]
            if len(too_small) or n_test < n_classes or n_train < n_classes:
                sparse_labels = ", ".join(
                    f"{label!r}（{int(count)} 筆）"
                    for label, count in too_small.head(5).items()
                )
                details = []
                if sparse_labels:
                    details.append(f"少於 2 筆的類別：{sparse_labels}")
                if n_test < n_classes or n_train < n_classes:
                    details.append(
                        f"切分後訓練集 {n_train} 筆、測試集 {n_test} 筆，"
                        f"但有 {n_classes} 個類別"
                    )
                raise ValueError(
                    "目前資料無法進行分層切分（" + "；".join(details) + "）。"
                    "請增加少數類別資料、減少類別數，或調整切分比例。"
                )
            stratify = df[target].astype(str)
        idx_tr, idx_te = train_test_split(
            np.arange(len(df)), test_size=test_size,
            random_state=RANDOM_STATE, stratify=stratify)
    elif method == "group":
        test_size = SPLIT_OPTIONS[choices["split_label"]]
        group_col = choices.get("group_col")
        if not group_col or group_col not in df.columns:
            raise ValueError("依群組切分需選擇群組欄位（如個體 ID）。")
        groups = df[group_col].astype(str)
        if groups.nunique() < 2:
            raise ValueError(f"群組欄位「{group_col}」只有 1 個群組，無法切分。")
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size,
                                     random_state=RANDOM_STATE)
        idx_tr, idx_te = next(splitter.split(df, groups=groups))
        if report is not None:
            overlap = set(groups.iloc[idx_tr]) & set(groups.iloc[idx_te])
            report.write(f"依群組切分（{group_col}）：訓練 {len(idx_tr):,} 筆／測試 {len(idx_te):,} 筆，"
                         f"群組重疊 {len(overlap)}（應為 0）。")
    else:
        test_size = SPLIT_OPTIONS[choices["split_label"]]
        idx_tr, idx_te, n_bad = time_split_indices(df, choices, test_size, report)
        if report is not None and n_bad:
            report.write(f"提醒：時間欄位「{choices['time_col']}」有 {n_bad:,} 筆無法解析，"
                         "已排除於訓練與測試之外。")
    train_raw = df.iloc[idx_tr].reset_index(drop=True)
    test_raw = df.iloc[idx_te].reset_index(drop=True)
    plan = choices.get("cleaning_plan")
    if plan:
        # Part_a 清洗計畫：決策可看全資料，參數（填補值/IQR 界線）只用訓練集估計
        import part_a as _part_a
        train_raw, _ = _part_a.apply_plan(train_raw.copy(), plan, target, fit_df=train_raw)
        if len(test_raw):
            test_raw, _ = _part_a.apply_plan(test_raw.copy(), plan, target, fit_df=train_raw)
        train_raw = train_raw.reset_index(drop=True)
        test_raw = test_raw.reset_index(drop=True)
        if report is not None:
            report.write("清洗計畫已於切分後套用：填補值與離群界線只用訓練集估計，測試集僅套用。")
    if choices.get("task_type") == "classification":
        train_classes = set(train_raw[target].astype(str).unique())
        test_classes = set(test_raw[target].astype(str).unique())
        if len(train_classes) < 2:
            found = "、".join(sorted(train_classes)) or "無"
            raise ValueError(
                f"切分後訓練集只有 {len(train_classes)} 個 Target 類別（{found}），"
                "分類模型至少需要 2 個類別。請調整時間截止點或切分方式。"
            )
        unseen_classes = sorted(test_classes - train_classes)
        if unseen_classes:
            labels = "、".join(unseen_classes[:10])
            raise ValueError(
                f"測試集有訓練集未出現的 Target 類別：{labels}。"
                "模型無法學習這些類別，請調整時間截止點或切分方式。"
            )
        train_raw = resample_train(train_raw, target, choices.get("imbalance", "none"), report)

    numeric, categorical, _, _ = classify_columns(df, target)
    numeric, categorical = exclude_time_column(numeric, categorical, choices.get("time_col"))
    dropped_constant = set(choices.get("dropped_constant", []))
    # ID 與疑似 Leakage 欄位都不能進入後續模型資料；分開保留設定，
    # 以便報告仍能說明每一類欄位的排除原因。
    id_cols = set(choices.get("id_cols", []))
    leakage_cols = set(choices.get("leakage_cols", []))
    excluded_features = id_cols | leakage_cols | {"_orig_id"}
    if choices.get("group_col"):
        excluded_features = excluded_features | {choices["group_col"]}
    numeric = [c for c in numeric if c not in excluded_features]
    categorical = [c for c in categorical if c not in excluded_features]
    out_tr, out_te = {}, {}
    # 保留所有原始欄名，避免虛擬變數名稱覆寫原始特徵或彼此覆寫。
    used_output_names = set(df.columns)
    fitted, log_rows, cat_info = {}, [], {}

    for col in df.columns:
        if col == "_orig_id":
            # 原始列編號：保留在輸出供 Part 4 分組 CV，不作為特徵
            out_tr[col] = train_raw[col].reset_index(drop=True)
            out_te[col] = test_raw[col].reset_index(drop=True)
            continue
        if col in dropped_constant or col in excluded_features:
            continue
        if col == target or (col not in numeric and col not in categorical):
            out_tr[col] = train_raw[col]
            out_te[col] = test_raw[col]
            continue

        if col in numeric:
            c = choices["numeric"][col]
            # log／sqrt 只能用於非負資料；以訓練集判斷，避免靜默產生 NaN。
            if not transform_allowed(train_raw[col], c["transform"]):
                raise ValueError(
                    f"欄位「{col}」的訓練集含負值，不能使用「{METHOD_NAME[c['transform']]}」。"
                    "請在 Part_b 改選「不轉換」或其他方式。"
                )
            if report is not None and not transform_allowed(test_raw[col], c["transform"]):
                neg_test = int((test_raw[col].dropna() < 0).sum())
                if neg_test:
                    report.write(f"提醒：欄位「{col}」測試集有 {neg_test:,} 筆負值，"
                                 f"套用「{METHOD_NAME[c['transform']]}」後將成為 NaN。")
            tr_t = transform_values(train_raw[col], c["transform"])
            te_t = transform_values(test_raw[col], c["transform"])
            params = fit_scale(tr_t, c["scale"])
            tr_s = apply_scale(tr_t, c["scale"], params)
            te_s = apply_scale(te_t, c["scale"], params)
            out_tr[col] = tr_s
            out_te[col] = te_s
            fitted[col] = {"transform": c["transform"], "scale": c["scale"], "params": params}

            oor = (None if choices.get("task_type") == "clustering"
                   else out_of_range_count(te_s, c["scale"], params))
            log_rows.append({
                "column": col,
                "transform": c["transform"],
                "scale": c["scale"],
                "skew_before": float(train_raw[col].skew()),
                "skew_after": float(tr_s.skew()),
                "mean_after": float(tr_s.mean()),
                "std_after": float(tr_s.std()),
                "test_out_of_range": oor,
            })
            continue

        # 類別欄位：依訓練集的類別建立虛擬變數
        cats = sorted(train_raw[col].dropna().astype(str).unique())
        tr_str = train_raw[col].astype(str)
        te_str = test_raw[col].astype(str)
        encoded_columns = []
        for cat in cats:
            base_name = f"{col}_{cat}"
            name = base_name
            suffix = 2
            while name in used_output_names:
                name = f"{base_name}_{suffix}"
                suffix += 1
            used_output_names.add(name)
            encoded_columns.append(name)
            out_tr[name] = (tr_str == cat).astype(int).where(train_raw[col].notna())
            out_te[name] = (te_str == cat).astype(int).where(test_raw[col].notna())
        unseen = int((~te_str.isin(cats) & test_raw[col].notna()).sum())
        cat_info[col] = {
            "categories": cats,
            "encoded_columns": encoded_columns,
            "test_unseen_rows": unseen,
        }

    train_out = pd.DataFrame(out_tr)
    test_out = pd.DataFrame(out_te)
    return train_out, test_out, fitted, log_rows, cat_info, len(train_raw), len(test_raw)


def transform_new_data(df, preprocessing, features):
    """依 Part_b 訓練時的設定轉換新資料，欄位順序與模型特徵清單一致。

    preprocessing 可傳入 standardization_params.json 讀出的 dict；features
    為 Part 4 已儲存模型中的特徵清單。訓練時未見過的類別會全部編成 0。
    """
    if df.columns.duplicated().any():
        raise ValueError("新資料有重複欄名，請先整理欄位名稱。")
    if not isinstance(preprocessing, dict):
        raise ValueError("缺少有效的 Part_b 前處理設定。")

    fitted = preprocessing.get("fitted", {})
    categories = preprocessing.get("categories", {})
    encoded_lookup = {}
    for source_col, info in categories.items():
        encoded_columns = info.get("encoded_columns", [])
        cats = info.get("categories", [])
        if len(encoded_columns) != len(cats):
            raise ValueError(
                f"前處理設定缺少「{source_col}」的類別欄名對照；"
                "請使用包含編碼欄位資訊的 Part_b 設定檔。"
            )
        for category, encoded_col in zip(cats, encoded_columns):
            encoded_lookup[encoded_col] = (source_col, category)

    output = {}
    missing_sources = set()
    for feature in features:
        if feature in fitted:
            if feature not in df.columns:
                missing_sources.add(feature)
                continue
            settings = fitted[feature]
            transformed = transform_values(df[feature], settings["transform"])
            output[feature] = apply_scale(
                transformed, settings["scale"], settings["params"]
            )
        elif feature in encoded_lookup:
            source_col, category = encoded_lookup[feature]
            if source_col not in df.columns:
                missing_sources.add(source_col)
                continue
            values = df[source_col]
            output[feature] = (
                (values.astype(str) == category).astype(int)
                .where(values.notna())
            )
        elif feature in df.columns:
            output[feature] = df[feature]
        else:
            missing_sources.add(feature)

    if missing_sources:
        raise ValueError(
            "新資料缺少模型需要的原始欄位：" + "、".join(map(str, sorted(missing_sources)))
        )
    return pd.DataFrame(output, index=df.index).reindex(columns=list(features))


def check_replay_consistency(saved_fitted, new_fitted, report):
    mismatch = []
    for col, saved in saved_fitted.items():
        new = new_fitted.get(col)
        if new is None:
            mismatch.append(f"{col}（欄位不存在）")
            continue
        for key, val in saved["params"].items():
            if not np.isclose(val, new["params"].get(key, np.nan), equal_nan=True):
                mismatch.append(f"{col}（{key}：{val} → {new['params'].get(key)}）")
                break
    if mismatch:
        report.write("提醒：重播時以下欄位的參數與原設定不同，原始資料可能已變動：")
        for item in mismatch:
            report.write(f"  - {item}")
    else:
        report.write("重播檢查：參數與原設定一致。")


# ============================================================
# 5. 報告輸出
# ============================================================

def write_log(report, choices, log_rows, cat_info, n_train, n_test, train_out, test_out):
    section(report, "【1. 切分與設定】")
    no_split = choices.get("task_type") == "clustering" or choices.get("split_method") == "none"
    is_cutoff = choices.get("split_method") == "time_cutoff"
    ratio_text = ("不切分" if no_split else
                  "不適用（由截止點決定）" if is_cutoff else choices["split_label"])
    target_label = choices.get("target")
    if target_label is None:
        target_label = "無（分群）"
    report.write(format_table(
        ["項目", "內容"],
        [["Target", target_label],
         ["任務類型", choices["task_type"]],
         ["適用的 Part4 版本", ("分類版" if choices["task_type"] == "classification"
                             else "迴歸版" if choices["task_type"] == "regression"
                             else "不適用（分群）")],
         ["切分比例", ratio_text],
         ["切分方式", "不切分" if no_split else
          SPLIT_METHOD_LABEL.get(choices.get("split_method", "random"))],
         ["時間欄位", choices.get("time_col") or "未使用"],
         ["截止點", choices.get("cutoff") or "未使用"],
         ["random_state", str(RANDOM_STATE)],
         ["使用資料筆數" if no_split else "訓練筆數", f"{n_train:,}"],
         ["測試筆數", "不適用" if no_split else f"{n_test:,}"],
         ["實際測試比例", "不適用" if no_split else f"{n_test / (n_train + n_test):.1%}"],
         ["不平衡處理", IMBALANCE_LABEL.get(choices.get("imbalance", "none"), "不處理")]],
        ["left", "left"],
    ))
    if no_split:
        report.write("說明：此為無監督分群準備；全體資料不切分，轉換與縮放參數由全體資料計算。")
    else:
        report.write("說明：縮放與轉換參數只由訓練集計算，測試集只套用訓練集的參數。")
    dropped = choices.get("dropped_constant", [])
    if dropped:
        report.write(f"已排除常數欄位（只有一個值）：{', '.join(dropped)}")
    id_cols = choices.get("id_cols", [])
    if id_cols:
        report.write(f"已排除 ID 欄位（不作為特徵，不輸出）：{', '.join(id_cols)}")
    leakage_cols = choices.get("leakage_cols", [])
    if leakage_cols:
        report.write(f"已排除疑似 Leakage 欄位（不作為特徵，不輸出）：{', '.join(leakage_cols)}")

    section(report, "【2. 數值欄位的轉換與縮放】")
    if log_rows:
        rows = []
        for r in log_rows:
            oor = "-" if r["test_out_of_range"] is None else f"{r['test_out_of_range']:,}"
            rows.append([
                r["column"], r["transform"], r["scale"],
                f"{r['skew_before']:.3f}", f"{r['skew_after']:.3f}",
                f"{r['mean_after']:.4f}", f"{r['std_after']:.4f}", oor,
            ])
        report.write(format_table(
            ["欄位", "轉換", "縮放", "偏態（前）", "偏態（後）",
             "全體資料平均（後）" if no_split else "訓練集平均（後）",
             "全體資料標準差（後）" if no_split else "訓練集標準差（後）",
             "測試集超出範圍筆數"],
            rows, ["left", "left", "left", "right", "right", "right", "right", "right"],
        ))
        if not no_split:
            report.write("說明：偏態接近 0 代表分布較對稱；超出範圍筆數代表測試集有值落在訓練集範圍之外。")
    else:
        report.write("沒有需要轉換或縮放的數值欄位。")

    section(report, "【3. 類別欄位（虛擬變數）】")
    if cat_info:
        rows = [[c, f"{len(i['categories'])}",
                 "不適用" if no_split else f"{i['test_unseen_rows']:,}"]
                for c, i in cat_info.items()]
        report.write(format_table(
            ["欄位", "類別數（依全體資料）" if no_split else "類別數（依訓練集）",
             "測試集未出現於訓練集的筆數（不適用）" if no_split
             else "測試集未出現於訓練集的筆數"],
            rows, ["left", "right", "right"],
        ))
        if not no_split:
            report.write("說明：測試集中訓練集沒有的類別，在虛擬變數中全部為 0。")
    else:
        report.write("沒有需要轉為虛擬變數的類別欄位。")

    section(report, "【4. 輸出檔案摘要】")
    output_rows = [["分群準備資料" if no_split else "訓練檔",
                    f"{len(train_out):,}", f"{train_out.shape[1]:,}"]]
    if not no_split:
        output_rows.append(["測試檔", f"{len(test_out):,}", f"{test_out.shape[1]:,}"])
    report.write(format_table(
        ["檔案", "列數", "欄數"],
        output_rows,
        ["left", "right", "right"],
    ))


# ============================================================
# 6. 主流程
# ============================================================

def build_preset(state, columns, report):
    """依共用設定決定預設值：完整且使用者同意沿用 → 全部沿用；只有 Target → 只沿用 Target。"""
    saved = saved_setup(state, columns)
    if saved is None:
        return {}
    complete = "task_type" in saved and "id_cols" in saved
    if complete:
        if ask_reuse_setup(saved):
            report.write(f"已沿用共用設定（來源：{saved.get('set_by')}）。")
            return saved
        return {}
    return {"target": saved["target"]}


def save_choices_to_setup(state, choices):
    """把本步驟確定的 Target、任務類型、ID 寫入共用設定（保留其他步驟已設定的欄位）。"""
    old = state.get("setup") or {}
    keep = old if old.get("target") == choices["target"] else {}
    new = {**keep,
           "target": choices["target"],
           "task_type": choices["task_type"],
           "id_cols": list(choices.get("id_cols", []))}
    save_setup(state, new, STEP_NAME)


def run_part_b(df, choices, out_dir, report, replay=False, saved=None, source_name=None):
    """
    計算層：執行標準化與切分，寫出訓練檔、測試檔、設定檔與紀錄。
    不呼叫 input()，可直接給 Streamlit 使用。
    - replay=True 時不覆寫設定檔，改為檢查參數是否與原設定一致（需傳入 saved）。
    回傳 dict：train_path、test_path（分群為 None）、params_path、log_path、n_train、n_test。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    params_path = out_dir / PARAMS_FILENAME
    report_path = out_dir / LOG_FILENAME
    if source_name:
        choices = {**choices, "source_file": source_name}
    stem = dataset_stem(source_name) if source_name else "data"

    train_out, test_out, fitted, log_rows, cat_info, n_tr, n_te = standardize(df, choices, report)

    if replay and saved is not None:
        check_replay_consistency(saved["fitted"], fitted, report)
    else:
        params_path.write_text(json.dumps({
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "choices": choices,
            "fitted": fitted,
            "categories": cat_info,
            "zero_replacement": ZERO_REPLACEMENT,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        report.write(f"標準化設定已儲存：{params_path.resolve()}")

    no_split = choices.get("task_type") == "clustering" or choices.get("split_method") == "none"
    if no_split:
        train_path = out_dir / f"{stem}_cluster_std.csv"
        test_path = None
    else:
        train_path = out_dir / f"{stem}_train_std.csv"
        test_path = out_dir / f"{stem}_test_std.csv"
    train_out.to_csv(train_path, index=False, encoding="utf-8-sig")
    if test_path is not None:
        test_out.to_csv(test_path, index=False, encoding="utf-8-sig")

    write_log(report, choices, log_rows, cat_info, n_tr, n_te, train_out, test_out)
    report.write(
        f"\n{'分群準備資料' if no_split else '訓練檔'}已輸出：{train_path.resolve()}"
    )
    if test_path is not None:
        report.write(f"測試檔已輸出：{test_path.resolve()}")
    report.write(f"紀錄已輸出：{report_path.resolve()}")
    return {
        "train_path": str(train_path),
        "test_path": str(test_path) if test_path is not None else None,
        "params_path": str(params_path),
        "log_path": str(report_path),
        "n_train": n_tr,
        "n_test": n_te,
    }


def main():
    state = load_state()
    gate = step_gate("Part_b 切分與標準化")
    if gate == "quit":
        print("已結束流程。")
        return
    if gate == "skip":
        print("已跳過 Part_b，輸入檔維持不變。")
        return

    input_path = choose_input(state)
    stem = dataset_stem(input_path)
    out_dir = output_dir(stem, STEP_NAME)
    params_path = out_dir / PARAMS_FILENAME
    report_path = out_dir / LOG_FILENAME
    report = ReportWriter(report_path)

    try:
        report.write("正在載入資料……")
        df = load_data(input_path)
        if df.empty or df.shape[1] == 0:
            report.write("錯誤：資料為空或沒有欄位。")
            return

        section(report, "Standardization（Part 0b）")
        report.write(format_table(
            ["項目", "內容"],
            [["資料檔案", Path(input_path).name],
             ["資料筆數", f"{len(df):,}"],
             ["執行時間", datetime.now().strftime("%Y-%m-%d %H:%M:%S")]],
            ["left", "left"],
        ))

        replay = False
        saved = None
        if params_path.exists():
            mode = ask_choice(
                "偵測到既有標準化設定檔，請選擇：",
                ["重播既有設定（不再逐步詢問）", "重新逐步設定"])
            replay = mode.startswith("重播")

        if replay:
            saved = json.loads(params_path.read_text(encoding="utf-8"))
            choices = saved["choices"]
            report.write(f"已重播設定檔：{params_path.resolve()}")
        else:
            preset = build_preset(state, list(df.columns), report)
            choices = interactive_choices(df, preset)
            choices["source_file"] = Path(input_path).name
        save_choices_to_setup(state, choices)

        result = run_part_b(df, choices, out_dir, report,
                            replay=replay, saved=saved, source_name=Path(input_path).name)
        record_step(state, STEP_NAME, result["train_path"], note=f"輸入：{Path(input_path).name}")

    except Exception as error:
        report.write("\n程式執行時發生錯誤：")
        report.write(f"{type(error).__name__}: {error}")
        raise
    finally:
        report.close()


if __name__ == "__main__":
    main()
