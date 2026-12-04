"""
網頁版的建議與提醒（只計算、不替使用者決定；畫面呈現由 app.py 負責）。
重用 part_a、part_b 既有的偵測與診斷函式，規則與命令列版一致。
"""

import pandas as pd

import part_1
import part_a
import part_b
from common import is_datetime_like


def _numeric_columns(df):
    return [c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])
            and df[c].nunique() > 2]


def part1_hints(df):
    """Part 1 的建議清單：[(等級 'warn' 或 'info', 文字)]，並給出建議的下一步。"""
    items = []
    action_needed = False

    text_cols = [c for c in df.columns if part_a.is_text_column(df[c])]

    pseudo = []
    for col in text_cols:
        counts = part_a.detect_pseudo_missing(df[col])
        if not counts.empty:
            tokens = "、".join(f"{'<空白>' if t == '' else t}" for t in counts.index)
            pseudo.append(f"{col}（{tokens}）")
    if pseudo:
        action_needed = True
        items.append(("warn", "疑似缺失標記：" + "；".join(pseudo) +
                      "。建議到 Part_a 第 1 項，轉為 NaN 後再處理。"))

    trailing = [c for c in text_cols if part_a.detect_trailing_space(df[c])]
    if trailing:
        action_needed = True
        items.append(("info", "含前後空白的文字欄位：" + "、".join(trailing) +
                      "。建議到 Part_a 第 2 項去除空白。"))

    numeric_str = []
    for col in text_cols:
        rate = part_a.detect_numeric_string_rate(df[col])
        if rate is not None and rate >= part_a.NUMERIC_CONVERT_MIN_RATE:
            numeric_str.append(f"{col}（{rate * 100:.0f}% 可解析）")
    if numeric_str:
        action_needed = True
        items.append(("info", "文字形式的數字欄位：" + "、".join(numeric_str) +
                      "。建議到 Part_a 第 3 項轉為數值。"))

    dates = [c for c in text_cols if is_datetime_like(df[c])]
    if dates:
        action_needed = True
        items.append(("info", "疑似日期的文字欄位：" + "、".join(dates) +
                      "。建議到 Part_a 第 4 項轉為日期時間。"))

    n_dup = part_a.count_duplicate_rows(df)
    if n_dup > 0:
        action_needed = True
        items.append(("warn", f"完全重複的列共 {n_dup:,} 筆。建議到 Part_a 第 5 項處理。"))

    high_missing, some_missing = [], []
    for col in df.columns:
        n_missing, rate = part_a.detect_missing(df[col])
        if n_missing == 0:
            continue
        some_missing.append(f"{col}（{rate * 100:.1f}%）")
        if rate >= part_a.HIGH_MISSING_THRESHOLD:
            high_missing.append(f"{col}（{rate * 100:.1f}%）")
    if high_missing:
        action_needed = True
        items.append(("warn", "高缺失欄位（≥ 30%）：" + "、".join(high_missing) +
                      "。建議先評估是否保留此欄。"))
    if some_missing:
        action_needed = True
        items.append(("info", "有缺失值的欄位：" + "、".join(some_missing) +
                      "。建議到 Part_a 第 8 項逐欄選擇處理方式。"))

    numeric = _numeric_columns(df)
    outliers, skewed, scale_hints = [], [], []
    for col in numeric:
        n_out = part_b.outlier_count(df[col])
        if n_out:
            outliers.append(f"{col}（{n_out:,} 筆）")
        info = part_b.describe_numeric(df[col])
        if not (info["skew"] != info["skew"]) and abs(info["skew"]) >= part_b.SKEW_STRONG:
            skewed.append(f"{col}（偏態 {info['skew']:.2f}）")
        ratio_text = part_b.ratio_hint(info)
        if ratio_text:
            scale_hints.append(f"{col}：{ratio_text}")
    if outliers:
        action_needed = True
        items.append(("info", "IQR 離群值欄位：" + "、".join(outliers) +
                      "。建議到 Part_a 第 9 項逐欄決定，或在 Part_b 轉換後再觀察。"))
    if skewed:
        items.append(("info", "明顯偏態的數值欄位：" + "、".join(skewed) +
                      "。建議到 Part_b 的轉換建議欄查看各轉換後的偏態預覽。"))
    if scale_hints:
        items.append(("info", "數量級差距大（建議縮放）：" + "；".join(scale_hints)))

    # 相關性（與 Part 1 報告相同門檻）
    if len(numeric) >= 2:
        corr = df[numeric].corr().abs()
        high_pairs, n_moderate = [], 0
        for i in range(len(numeric)):
            for j in range(i + 1, len(numeric)):
                r = corr.iloc[i, j]
                if r != r:
                    continue
                if r >= part_1.HIGH_CORRELATION_THRESHOLD:
                    high_pairs.append(f"{numeric[i]} 與 {numeric[j]}（|r|={r:.2f}）")
                elif r >= part_1.MODERATE_CORRELATION_THRESHOLD:
                    n_moderate += 1
        if high_pairs:
            shown = "；".join(high_pairs[:10]) + ("…" if len(high_pairs) > 10 else "")
            items.append(("warn", f"高度相關的欄位組合（|r| ≥ {part_1.HIGH_CORRELATION_THRESHOLD}）：" + shown +
                          "。建議評估保留哪一欄，避免多重共線。"))
        if n_moderate:
            items.append(("info", f"中度相關的欄位組合（|r| ≥ {part_1.MODERATE_CORRELATION_THRESHOLD}）共 {n_moderate} 組。"))

    # 類別比例與高基數（與 Part 1 報告相同門檻）
    cat_cols = [c for c in text_cols if 1 < df[c].nunique() <= part_1.SUMMARY_HIGH_CARDINALITY_LIMIT]
    skewed_cat = []
    for col in cat_cols:
        counts = df[col].value_counts()
        ratio = counts.max() / counts.min()
        if ratio >= part_1.SUMMARY_IMBALANCE_RATIO_LIMIT:
            skewed_cat.append(f"{col}（最多數 ÷ 最少數 = {ratio:.1f}）")
    if skewed_cat:
        items.append(("info", "類別比例差距大的欄位：" + "、".join(skewed_cat) + "。"))
    high_card = [c for c in text_cols if df[c].nunique() > part_1.SUMMARY_HIGH_CARDINALITY_LIMIT]
    if high_card:
        items.append(("info", "高基數類別欄位（唯一值 > 20）：" + "、".join(high_card) +
                      "。直接 One-Hot 會產生過多欄位，建議先檢查分類粒度。"))

    if action_needed:
        items.append(("info", "建議下一步：先到 Part_a 處理上列項目，再進入 Part_b。"))
    else:
        items.append(("info", "建議下一步：目前沒有需要清洗的明顯問題，可直接進入 Part_b。"))
    return items


def numeric_table(df, target, id_cols, leakage_cols):
    """Part_b 數值欄位的診斷與轉換建議（偏態、離群值、建議轉換與說明）。"""
    drop = [c for c in (id_cols + leakage_cols) if c in df.columns]
    sub = df.drop(columns=drop)
    numeric, _, _, _ = part_b.classify_columns(sub, target)
    if not numeric:
        return []
    return part_b.numeric_diagnostics(sub, numeric, sub, sub)


def partb_hints(df, target, task_type):
    """Part_b 的提醒（分類任務的類別不平衡）。"""
    items = []
    if task_type == "classification" and target in df.columns:
        diag = part_b.class_diagnostics(df, target)
        if diag["level"] == "imbalanced":
            items.append(("warn",
                          f"類別不平衡：最多數類別是最少數類別的 {diag['ratio']:,.1f} 倍。"
                          "可在切分設定的「類別不平衡處理」選擇過採樣或欠採樣（只作用於訓練集）。"))
        elif diag["level"] == "balanced":
            items.append(("info", f"類別分布相對平衡（最多數與最少數的比為 {diag['ratio']:.1f} 倍）。"))
        if diag["level"] != "single" and diag["min_count"] < part_b.MINORITY_WARN_COUNT:
            items.append(("warn", f"最少數類別只有 {diag['min_count']} 筆，請確認是否足以代表該類別。"))
    return items


def summary_metrics(df):
    """Part 1 摘要指標（供不同資料之間比較），只計算數字，不給建議。"""
    numeric = _numeric_columns(df)
    skew_vals = [part_b.describe_numeric(df[c])["skew"] for c in numeric]
    n_skewed = sum(1 for s in skew_vals if s == s and abs(s) >= part_b.SKEW_STRONG)
    n_outlier_cols = sum(1 for c in numeric if (part_b.outlier_count(df[c]) or 0) > 0)
    missing_rate = df.isna().mean()
    return {
        "列數": len(df),
        "欄數": df.shape[1],
        "缺失格數": int(df.isna().sum().sum()),
        "有缺失的欄位數": int((missing_rate > 0).sum()),
        "高缺失欄位數（≥30%）": int((missing_rate >= part_a.HIGH_MISSING_THRESHOLD).sum()),
        "完全重複列": part_a.count_duplicate_rows(df),
        "偏態明顯的數值欄位數": n_skewed,
        "有離群值的數值欄位數": n_outlier_cols,
    }


def column_findings(df, col):
    """單一欄位的 Part 1 發現（給 Part_a 逐題顯示用）；回傳文字清單，無發現時為空清單。"""
    s = df[col]
    items = []
    n_missing, rate = part_a.detect_missing(s)
    if n_missing:
        items.append(f"缺失 {n_missing:,} 筆（{rate * 100:.1f}%）")
    if part_a.is_text_column(s):
        counts = part_a.detect_pseudo_missing(s)
        if not counts.empty:
            items.append("疑似缺失標記：" + "、".join(
                "<空白>" if t == "" else str(t) for t in counts.index))
        if part_a.detect_trailing_space(s):
            items.append("含前後空白")
        rate_num = part_a.detect_numeric_string_rate(s)
        if rate_num is not None and rate_num >= part_a.NUMERIC_CONVERT_MIN_RATE:
            items.append(f"數字字串可解析 {rate_num * 100:.0f}%")
        if is_datetime_like(s):
            items.append("疑似日期字串")
        rare = part_a.detect_rare_categories(s)
        if rare:
            items.append(f"稀少類別 {len(rare)} 個（占比 < {part_a.RARE_CATEGORY_THRESHOLD:.0%}）")
    else:
        info = part_b.describe_numeric(s)
        if info["skew"] == info["skew"] and abs(info["skew"]) >= part_b.SKEW_STRONG:
            items.append(f"偏態 {info['skew']:.2f}")
        n_out = part_b.outlier_count(s)
        if n_out:
            items.append(f"IQR 離群值 {n_out:,} 筆")
    return items
