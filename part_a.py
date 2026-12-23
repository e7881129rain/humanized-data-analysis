"""
Part 0 — Data Cleaning（互動式清理模組）
用途：依使用者逐步確認的選擇清理原始資料。每一步寫入清理紀錄與 JSON 設定，
      設定可重播，確保同一份清理流程可重現。

設計原則
1. 不覆寫原始檔，輸出 *_cleaned.csv。
2. Target 欄位不參與任何清理動作。
3. 每一步都由使用者確認；不做無提示的自動處理。
4. 缺失值與離群值的處理方式由使用者逐欄選擇。
5. 每個動作寫入清理紀錄（步驟、欄位、影響筆數、前後範例）。
6. 所有選擇存成 JSON；重播時不再逐步詢問，確保結果一致。
7. 不做模型推薦、不訓練模型。

工作流程：Part 1 觀察 → Part 0 清理 → Part 1 驗證 → Part 2、Part 3 建模。
清理後的檔案，程式會詢問是否自動改用它繼續後續步驟。

需與 common.py 放在同一資料夾。
必要套件：
    python -m pip install pandas numpy openpyxl
"""

import json
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from common import (
    PSEUDO_MISSING_TOKENS, ReportWriter, load_data, format_table,
    section, is_datetime_like, ask_choice, ask_multi_choice, ask_multi_choice_index,
    load_state, save_state, record_step, choose_input, step_gate, ask_use_cleaned,
    saved_setup, update_setup, ask_reuse_setup,
    dataset_stem, output_dir,
)


# ============================================================
# 0. 使用者設定
# ============================================================

STEP_NAME = "part_a"   # 輸出資料夾名稱：outputs/<資料名>/part_a/
LOG_FILENAME = "cleaning_log.txt"
CONFIG_FILENAME = "cleaning_config.json"

# 數值轉換：移除這些符號後再判斷是否為數字
NUMERIC_SYMBOL_PATTERN = r"[,，$＄%％￥\s]"
# 數值轉換建議門檻：可解析為數字的比例需達此值才提議轉換
NUMERIC_CONVERT_MIN_RATE = 0.95

# 稀少類別門檻（與 Part 1 一致）
RARE_CATEGORY_THRESHOLD = 0.05
MERGE_LABEL = "其他"

# 高缺失提醒門檻
HIGH_MISSING_THRESHOLD = 0.30

# IQR 離群值倍數（與 Part 1 一致）
IQR_MULTIPLIER = 1.5
# 離群值檢查略過唯一值數不超過此值的數值欄位（視為類別編碼，如 0/1 旗標）
OUTLIER_MIN_UNIQUE = 11

YES_NO = ["是", "否"]

MISSING_OPTIONS_NUMERIC = [
    ("保留缺失", "keep"),
    ("中位數補值", "impute_median"),
    ("刪除含缺失的列", "drop_rows"),
    ("刪除此欄位", "drop_column"),
]
MISSING_OPTIONS_TEXT = [
    ("保留缺失", "keep"),
    ("眾數補值", "impute_mode"),
    ("刪除含缺失的列", "drop_rows"),
    ("刪除此欄位", "drop_column"),
]
OUTLIER_OPTIONS = [
    ("保留", "keep"),
    ("截斷至 IQR 上下限", "clip"),
    ("設為缺失（NaN）", "to_nan"),
    ("刪除該列", "drop_rows"),
]


# ============================================================
# 1. 共用小工具
# ============================================================

def is_text_column(series):
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def text_columns(df, target):
    return [c for c in df.columns if c != target and is_text_column(df[c])]


def yes_no(prompt):
    return ask_choice(prompt, YES_NO) == "是"


def short_examples(values, n=3):
    items = [str(v) for v in values][:n]
    return "、".join(items) if items else "-"


def make_entry(step, column, detail, rows_affected, before="-", after="-"):
    return {
        "step": step,
        "column": column,
        "detail": detail,
        "rows_affected": int(rows_affected),
        "before": before,
        "after": after,
    }


# ============================================================
# 2. 單一步驟的套用（互動與重播共用同一套邏輯）
# ============================================================

def apply_step(df, step, target, fit_df=None):
    # fit_df：參數（中位數/眾數/IQR 界線）只用 fit_df 估計，避免切分前全資料洩漏
    """套用一個清理步驟，回傳 (新 DataFrame, 紀錄項目)。"""
    col = step.get("column")
    kind = step["type"]

    if col is not None and col == target:
        return df, make_entry(kind, col, "略過：此欄位為 Target", 0)
    if col is not None and col not in df.columns:
        return df, make_entry(kind, col, "略過：欄位不存在（可能已被前面步驟刪除）", 0)

    if kind == "pseudo_missing":
        s = df[col]
        normalized = s.dropna().astype(str).str.strip().str.lower()
        tokens = set(step["tokens"])
        idx = normalized[normalized.isin(tokens)].index
        before = short_examples(df.loc[idx, col])
        df.loc[idx, col] = np.nan
        return df, make_entry(kind, col, f"標記轉為 NaN：{', '.join(step['tokens'])}",
                              len(idx), before, "NaN")

    if kind == "trim":
        s = df[col]
        mask = s.notna() & (s.astype(str) != s.astype(str).str.strip())
        before = short_examples(df.loc[mask, col])
        df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()
        after = short_examples(df.loc[mask, col])
        return df, make_entry(kind, col, "去除前後空白", int(mask.sum()), before, after)

    if kind == "to_numeric":
        s = df[col]
        before = short_examples(s.dropna())
        text = s.astype(str).str.replace(NUMERIC_SYMBOL_PATTERN, "", regex=True)
        new = pd.to_numeric(text, errors="coerce")
        new[s.isna()] = np.nan
        failed = int((new.isna() & s.notna()).sum())
        df[col] = new
        converted = int(s.notna().sum()) - failed
        after = short_examples(new.dropna())
        return df, make_entry(kind, col,
                              f"移除符號後轉為數值；無法轉換 {failed:,} 筆（設為 NaN）",
                              converted, before, after)

    if kind == "to_datetime":
        s = df[col]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            new = pd.to_datetime(s, errors="coerce")
        failed = int((new.isna() & s.notna()).sum())
        before = short_examples(s.dropna())
        df[col] = new
        return df, make_entry(kind, col,
                              f"轉為日期時間；無法解析 {failed:,} 筆（設為 NaT）",
                              int(s.notna().sum()) - failed, before,
                              short_examples(new.dropna()))

    if kind == "drop_duplicates":
        before_n = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        return df, make_entry(kind, None, "刪除完全重複的列（保留第一筆）",
                              before_n - len(df))

    if kind == "drop_duplicate_id":
        before_n = len(df)
        df = df.drop_duplicates(subset=[col], keep="first").reset_index(drop=True)
        return df, make_entry(kind, col, f"依欄位「{col}」刪除重複（保留第一筆）",
                              before_n - len(df))

    if kind == "merge_rare":
        categories = step["categories"]
        mask = df[col].isin(categories)
        before = short_examples(df.loc[mask, col].unique())
        df.loc[mask, col] = MERGE_LABEL
        return df, make_entry(kind, col,
                              f"稀少類別合併為「{MERGE_LABEL}」：{', '.join(categories)}",
                              int(mask.sum()), before, MERGE_LABEL)

    if kind == "missing":
        action = step["action"]
        n_missing = int(df[col].isna().sum())
        if action == "keep":
            return df, make_entry(kind, col, "保留缺失", 0)
        if action == "impute_median":
            if not pd.api.types.is_numeric_dtype(df[col]):
                return df, make_entry(kind, col, "略過：非數值欄位不可用中位數", 0)
            value = (fit_df if fit_df is not None and col in fit_df else df)[col].median()
            df[col] = df[col].fillna(value)
            return df, make_entry(kind, col, f"中位數補值（{value:.4f}）", n_missing)
        if action == "impute_mode":
            mode = (fit_df if fit_df is not None and col in fit_df else df)[col].mode(dropna=True)
            if mode.empty:
                return df, make_entry(kind, col, "略過：無有效眾數", 0)
            df[col] = df[col].fillna(mode.iloc[0])
            return df, make_entry(kind, col, f"眾數補值（{mode.iloc[0]}）", n_missing)
        if action == "drop_rows":
            before_n = len(df)
            df = df.dropna(subset=[col]).reset_index(drop=True)
            return df, make_entry(kind, col, "刪除含缺失的列", before_n - len(df))
        if action == "drop_column":
            df = df.drop(columns=[col])
            return df, make_entry(kind, col, "刪除此欄位", 0)

    if kind == "outlier":
        action = step["action"]
        s = pd.to_numeric(df[col], errors="coerce")
        fit_s = pd.to_numeric(fit_df[col], errors="coerce") if fit_df is not None and col in fit_df else s
        q1, q3 = fit_s.quantile(0.25), fit_s.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - IQR_MULTIPLIER * iqr, q3 + IQR_MULTIPLIER * iqr
        mask = ((s < lower) | (s > upper)).fillna(False)
        bounds = f"上下限 [{lower:.4f}, {upper:.4f}]"
        before = short_examples(s[mask])
        if action == "keep":
            return df, make_entry(kind, col, f"保留離群值（{bounds}）", 0)
        if action == "clip":
            df[col] = s.clip(lower, upper)
            return df, make_entry(kind, col, f"截斷至 {bounds}", int(mask.sum()), before,
                                  short_examples(df.loc[mask, col]))
        if action == "to_nan":
            df.loc[mask, col] = np.nan
            return df, make_entry(kind, col, f"設為 NaN（{bounds}）", int(mask.sum()),
                                  before, "NaN")
        if action == "drop_rows":
            before_n = len(df)
            df = df.loc[~mask].reset_index(drop=True)
            return df, make_entry(kind, col, f"刪除該列（{bounds}）", before_n - len(df))

    raise ValueError(f"未知的清理步驟：{kind} / {action if 'action' in step else ''}")


def apply_plan(df, steps, target, fit_df=None):
    """依序套用 JSON 中的所有步驟（重播用）；fit_df 給定時參數只用 fit_df 估計。"""
    log = []
    for step in steps:
        df, entry = apply_step(df, step, target, fit_df=fit_df)
        log.append(entry)
    return df, log


# ============================================================
# 3. 互動流程：每一步偵測、詢問、套用
# ============================================================

# ------------------------------------------------------------
# 3a. 偵測函式（只計算，不詢問；Streamlit 可直接呼叫）
# ------------------------------------------------------------

def detect_pseudo_missing(series):
    """回傳疑似缺失標記的次數（Series，標記已 strip 與小寫）；無則為空。"""
    s = series.dropna().astype(str).str.strip().str.lower()
    return s[s.isin(PSEUDO_MISSING_TOKENS)].value_counts()


def detect_trailing_space(series):
    """是否含前後空白。"""
    s = series.dropna().astype(str)
    return bool((s != s.str.strip()).any())


def detect_numeric_string_rate(series):
    """含數字符號的字串可解析為數字的比例；無符號或為空時回傳 None。"""
    s = series.dropna().astype(str)
    if s.empty or not s.str.contains(NUMERIC_SYMBOL_PATTERN, regex=True).any():
        return None
    cleaned = pd.to_numeric(s.str.replace(NUMERIC_SYMBOL_PATTERN, "", regex=True), errors="coerce")
    return float(cleaned.notna().mean())


def count_duplicate_rows(df):
    return int(df.duplicated().sum())


def count_duplicate_values(series):
    return int(series.dropna().duplicated().sum())


def detect_rare_categories(series):
    """稀少類別（占比低於門檻）的值清單；無或無非缺失值時為空清單。"""
    non_null = series.dropna()
    if non_null.empty:
        return []
    shares = non_null.value_counts(normalize=True)
    return [str(v) for v in shares[shares < RARE_CATEGORY_THRESHOLD].index]


def detect_missing(series):
    """回傳 (缺失筆數, 缺失比例)。"""
    n_missing = int(series.isna().sum())
    return n_missing, n_missing / len(series) if len(series) else 0.0


def detect_outliers(series):
    """
    IQR 離群值偵測（數值欄位、唯一值數達門檻、IQR > 0）。
    回傳 (離群筆數, 下限, 上限)；不適用時回傳 None。
    """
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return None
    s = series.dropna()
    if s.nunique() < OUTLIER_MIN_UNIQUE:
        return None
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return None
    lower, upper = q1 - IQR_MULTIPLIER * iqr, q3 + IQR_MULTIPLIER * iqr
    n_out = int(((s < lower) | (s > upper)).sum())
    if n_out == 0:
        return None
    return n_out, lower, upper


# ------------------------------------------------------------
# 3b. 互動流程：偵測 → 詢問 → 套用（每一步由使用者確認）
# ------------------------------------------------------------

def _yn(prompt, stage, column=None):
    return {"kind": "yes_no", "stage": stage, "column": column, "prompt": prompt}


def interview(df, target):
    """
    逐題清理問答（generator），命令列與 Streamlit 共用同一套流程。
    每次 yield 一題（dict）並接收答案；全部問完後回傳 (work, steps, log)。
    kind：
      info         只顯示文字（答案為 None）
      multi_index  多選，答案為選項索引清單（允許空）
      multi_names  多選，答案為欄位名稱清單（允許空）
      yes_no       是非題，答案為 True / False
      single       單選，答案為 labels 中的一個文字
    """
    work = df.copy()
    steps, log = [], []

    def do(step):
        nonlocal work
        work, entry = apply_step(work, step, target)
        steps.append(step)
        log.append(entry)

    # ---- 步驟 1：疑似缺失標記 → NaN ----
    yield {"kind": "info", "text": "\n【步驟 1】疑似缺失標記"}
    for col in text_columns(work, target):
        counts = detect_pseudo_missing(work[col])
        if counts.empty:
            continue
        tokens = list(counts.index)
        labels = [f"{'<空白>' if t == '' else t}（{counts[t]:,} 筆）" for t in tokens]
        chosen = yield {"kind": "multi_index", "stage": "pseudo_missing", "column": col,
                        "prompt": f"欄位「{col}」偵測到疑似缺失標記，請選擇要轉為 NaN 的標記：",
                        "labels": labels}
        if chosen:
            do({"type": "pseudo_missing", "column": col,
                "tokens": [tokens[i] for i in chosen]})

    # ---- 步驟 2：去除前後空白 ----
    yield {"kind": "info", "text": "\n【步驟 2】文字前後空白"}
    for col in text_columns(work, target):
        if detect_trailing_space(work[col]):
            if (yield _yn(f"欄位「{col}」含前後空白，是否去除？", "trim", col)):
                do({"type": "trim", "column": col})

    # ---- 步驟 3：含符號的數字字串 → 數值 ----
    yield {"kind": "info", "text": "\n【步驟 3】數字字串（含千分位、貨幣或百分比符號）"}
    for col in text_columns(work, target):
        rate = detect_numeric_string_rate(work[col])
        if rate is not None and rate >= NUMERIC_CONVERT_MIN_RATE:
            if (yield _yn(f"欄位「{col}」可解析為數字的比例 {rate * 100:.1f}%，是否轉為數值？"
                          "（注意：百分比 12% 會轉為 12）", "to_numeric", col)):
                do({"type": "to_numeric", "column": col})

    # ---- 步驟 4：日期字串 → 日期時間 ----
    yield {"kind": "info", "text": "\n【步驟 4】日期字串"}
    for col in text_columns(work, target):
        if is_datetime_like(work[col]):
            if (yield _yn(f"欄位「{col}」疑似日期，是否轉為日期時間？", "to_datetime", col)):
                do({"type": "to_datetime", "column": col})

    # ---- 步驟 5：完全重複列 ----
    yield {"kind": "info", "text": "\n【步驟 5】重複列"}
    n_dup = count_duplicate_rows(work)
    if n_dup > 0:
        if (yield _yn(f"完全重複的列共 {n_dup:,} 筆，是否刪除（保留第一筆）？",
                      "drop_duplicates")):
            do({"type": "drop_duplicates"})

    # ---- 步驟 6：重複 ID ----
    yield {"kind": "info", "text": "\n【步驟 6】重複 ID"}
    candidates = [c for c in work.columns if c != target]
    rows, ratios = [], {}
    for c in candidates:
        n_u = int(work[c].nunique(dropna=True))
        ratio = n_u / len(work) if len(work) else 0
        ratios[c] = ratio
    for c in sorted(candidates, key=lambda c: -ratios[c]):
        ratio = ratios[c]
        is_float = pd.api.types.is_float_dtype(work[c])
        judge = ("可能是 ID" if ratio >= 0.95 and not is_float
                 else ("重複多，不像 ID" if ratio < 0.5 else ""))
        rows.append({"欄位": c, "唯一值比例": f"{ratio:.0%}", "判斷": judge})
    likely = [r["欄位"] for r in rows if r["判斷"] == "可能是 ID"]
    id_prompt = "請選擇要檢查重複的 ID 欄位（可多選；不選表示不檢查）。" + (
        f"建議：{'、'.join(likely)}。" if likely else "目前沒有明顯的唯一 ID 欄位，可以不選。")
    id_cols = yield {"kind": "multi_names", "stage": "duplicate_id", "column": None,
                     "prompt": id_prompt, "labels": candidates, "table": rows,
                     "default": likely}
    for col in id_cols:
        n = count_duplicate_values(work[col])
        if n > 0:
            share = n / len(work) if len(work) else 0
            warn = (f"⚠ 此欄刪除會移除 {share:.0%} 的列，通常代表它不是唯一 ID，請確認。"
                    if share >= 0.5 else "")
            if (yield _yn(f"欄位「{col}」重複值 {n:,} 筆（占 {share:.0%}）。{warn}"
                          "是否依此欄刪除重複（保留第一筆）？", "drop_duplicate_id", col)):
                do({"type": "drop_duplicate_id", "column": col})

    # ---- 步驟 7：稀少類別 ----
    yield {"kind": "info", "text": "\n【步驟 7】稀少類別"}
    for col in text_columns(work, target):
        rare = detect_rare_categories(work[col])
        if rare:
            if (yield _yn(f"欄位「{col}」有 {len(rare)} 個稀少類別（<{RARE_CATEGORY_THRESHOLD:.0%}），"
                          f"是否合併為「{MERGE_LABEL}」？", "merge_rare", col)):
                do({"type": "merge_rare", "column": col, "categories": rare})

    # ---- 步驟 8：缺失值（逐欄選擇）----
    yield {"kind": "info", "text": "\n【步驟 8】缺失值（逐欄選擇處理方式）"}
    for col in [c for c in work.columns if c != target]:
        n_missing, rate = detect_missing(work[col])
        if n_missing == 0:
            continue
        options = (MISSING_OPTIONS_NUMERIC if pd.api.types.is_numeric_dtype(work[col])
                   else MISSING_OPTIONS_TEXT)
        note = "（高缺失，建議評估是否保留）" if rate >= HIGH_MISSING_THRESHOLD else ""
        choice = yield {"kind": "single", "stage": "missing", "column": col,
                        "prompt": f"欄位「{col}」缺失 {n_missing:,} 筆（{rate * 100:.2f}%）{note}，請選擇處理方式：",
                        "labels": [label for label, _ in options]}
        action = next(a for lbl, a in options if lbl == choice)
        if action != "keep":
            do({"type": "missing", "column": col, "action": action})

    # ---- 步驟 9：離群值（逐欄選擇）----
    yield {"kind": "info", "text": "\n【步驟 9】離群值（逐欄選擇處理方式）"}
    for col in [c for c in work.columns if c != target]:
        info = detect_outliers(work[col])
        if info is None:
            continue
        n_out, lower, upper = info
        choice = yield {"kind": "single", "stage": "outlier", "column": col,
                        "prompt": f"欄位「{col}」有 {n_out:,} 筆 IQR 離群值（上下限 [{lower:.4f}, {upper:.4f}]），請選擇處理方式：",
                        "labels": [label for label, _ in OUTLIER_OPTIONS]}
        action = next(a for lbl, a in OUTLIER_OPTIONS if lbl == choice)
        if action != "keep":
            do({"type": "outlier", "column": col, "action": action})

    return work, steps, log


def ask_question(q):
    """命令列：把一題交給 common 的提問函式，答案格式與 interview 相同。"""
    kind = q["kind"]
    if kind == "info":
        print(q["text"])
        return None
    if q.get("table"):
        print(format_table(list(q["table"][0].keys()),
                           [list(r.values()) for r in q["table"]],
                           ["left"] * len(q["table"][0])))
    if kind == "multi_index":
        return ask_multi_choice_index(q["prompt"], q["labels"], allow_empty=True)
    if kind == "multi_names":
        return ask_multi_choice(q["prompt"], q["labels"])
    if kind == "yes_no":
        return ask_choice(q["prompt"], YES_NO) == "是"
    return ask_choice(q["prompt"], q["labels"])


def run_interactive(df, target):
    """命令列版逐題問答，回傳 (work, steps, log)。"""
    gen = interview(df, target)
    try:
        q = next(gen)
        while True:
            q = gen.send(ask_question(q))
    except StopIteration as stop:
        return stop.value


# ============================================================
# 4. 報告輸出
# ============================================================

def write_log(report, log, df_before, df_after, target):
    section(report, "【1. 清理紀錄】")
    if not log:
        report.write("未套用任何清理動作。")
    else:
        rows = []
        for i, e in enumerate(log, start=1):
            rows.append([
                str(i), e["step"], e["column"] or "-", e["detail"],
                f"{e['rows_affected']:,}", e["before"], e["after"],
            ])
        report.write(format_table(
            ["#", "步驟", "欄位", "動作", "影響筆數", "前範例", "後範例"],
            rows, ["right", "left", "left", "left", "right", "left", "left"],
        ))

    section(report, "【2. 清理前後摘要】")
    rows = []
    for col in df_before.columns:
        if col not in df_after.columns:
            rows.append([col, str(df_before[col].dtype), "-",
                         f"{int(df_before[col].isna().sum()):,}", "-", "已刪除"])
            continue
        rows.append([
            col,
            str(df_before[col].dtype),
            str(df_after[col].dtype),
            f"{int(df_before[col].isna().sum()):,}",
            f"{int(df_after[col].isna().sum()):,}",
            "Target（未修改）" if col == target else "保留",
        ])
    report.write(format_table(
        ["欄位", "清理前型態", "清理後型態", "清理前缺失", "清理後缺失", "狀態"],
        rows, ["left", "left", "left", "right", "right", "left"],
    ))
    report.write(f"\n列數：{len(df_before):,} → {len(df_after):,}；"
                 f"欄數：{df_before.shape[1]:,} → {df_after.shape[1]:,}")


# ============================================================
# 5. 主流程
# ============================================================

def main():
    state = load_state()
    gate = step_gate("Part_a 資料清理")
    if gate == "quit":
        print("已結束流程。")
        return
    if gate == "skip":
        print("已跳過 Part_a，輸入檔維持不變。")
        return

    input_path = choose_input(state)
    stem = dataset_stem(input_path)
    out_dir = output_dir(stem, STEP_NAME)
    config_path = out_dir / CONFIG_FILENAME
    report_path = out_dir / LOG_FILENAME
    report = ReportWriter(report_path)

    try:
        report.write("正在載入資料……")
        df_raw = load_data(input_path)
        if df_raw.empty or df_raw.shape[1] == 0:
            report.write("錯誤：資料為空或沒有欄位。")
            return

        section(report, "Data Cleaning（Part 0）")
        report.write(format_table(
            ["項目", "內容"],
            [["原始檔案", Path(input_path).name],
             ["資料筆數", f"{len(df_raw):,}"],
             ["欄位數量", f"{df_raw.shape[1]:,}"],
             ["執行時間", datetime.now().strftime("%Y-%m-%d %H:%M:%S")]],
            ["left", "left"],
        ))

        saved = saved_setup(state, list(df_raw.columns))
        if saved is not None and ask_reuse_setup(saved):
            target = saved["target"]
            report.write(f"Target 沿用共用設定：{target}")
        else:
            target = ask_choice(
                "請選擇 Target（Y）欄位（此欄位不參與任何清理動作）：", list(df_raw.columns))
        update_setup(state, STEP_NAME, target)

        replay = False
        if config_path.exists():
            mode = ask_choice(
                "偵測到既有清理設定檔，請選擇：",
                ["重播既有設定（不再逐步詢問）", "重新逐步設定"])
            replay = mode.startswith("重播")

        if replay:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            if cfg["target"] != target:
                raise ValueError(
                    f"設定檔的 Target 為「{cfg['target']}」，與本次選擇「{target}」不同，"
                    "請重新逐步設定或刪除設定檔。")
            df_clean, log = apply_plan(df_raw.copy(), cfg["steps"], target)
            steps = cfg["steps"]
            report.write(f"已重播設定檔：{config_path.resolve()}")
        else:
            df_clean, steps, log = run_interactive(df_raw, target)
            cfg = {
                "source_file": Path(input_path).name,
                "target": target,
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "steps": steps,
            }
            config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
            report.write(f"清理設定已儲存：{config_path.resolve()}")

        cleaned_path = out_dir / f"{stem}_cleaned.csv"
        df_clean.to_csv(cleaned_path, index=False, encoding="utf-8-sig")

        write_log(report, log, df_raw, df_clean, target)
        report.write(f"\n清理後檔案已輸出：{cleaned_path.resolve()}")
        report.write(f"清理紀錄已輸出：{report_path.resolve()}")

        record_step(state, STEP_NAME, cleaned_path, note=f"輸入：{Path(input_path).name}")
        if ask_use_cleaned(cleaned_path):
            state["input_path"] = str(cleaned_path)
            save_state(state)
            report.write("已改用清理後的檔案作為之後步驟的輸入。")
        else:
            report.write("維持原始檔案作為之後步驟的輸入。")

    except Exception as error:
        report.write("\n程式執行時發生錯誤：")
        report.write(f"{type(error).__name__}: {error}")
        raise
    finally:
        report.close()


if __name__ == "__main__":
    main()
