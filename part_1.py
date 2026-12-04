"""
Part 1 — Data Quality Check
用途：通用資料品質診斷與資料處理提示。

設計原則
1. 依據實際匯入資料分析，不寫死特定資料集的欄位名稱。
2. 只診斷、提醒及提出方向，不自動修改原始資料。
3. 不進行模型推薦、不評估模型適用性、不訓練模型。
4. 模型準備度評估交由 Part 2；模型開發與評估交由 Part 3。
5. 報告採用「表格優先、文字說明只保留診斷結果與必要提醒」原則。

需與 common.py 放在同一資料夾。

必要套件：
    python -m pip install pandas numpy matplotlib seaborn openpyxl
"""

from pathlib import Path
from datetime import datetime
import unicodedata
import warnings

import numpy as np
import pandas as pd

from common import (
    PSEUDO_MISSING_TOKENS,
    ReportWriter,
    load_data,
    format_table,
    section,
    safe_percent,
    is_datetime_like,
    get_category_columns,
    get_numeric_columns,
    load_state, record_step, choose_input, step_gate, dataset_stem, output_dir,
)
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 0. 使用者設定
# ============================================================

# 輸入檔由流程選擇（common.choose_input），輸出位置為 outputs/<資料名>/part_1/
STEP_NAME = "part_1"

# 報告與圖表輸出資料夾（由 main 依輸入檔設定）

# 類別比例低於此門檻時，提醒可能是稀少類別
RARE_CATEGORY_THRESHOLD = 0.05

# 缺失比例達此門檻時，提醒需特別評估欄位用途
HIGH_MISSING_THRESHOLD = 0.30

# 相關係數提示門檻（使用絕對值）
HIGH_CORRELATION_THRESHOLD = 0.80
MODERATE_CORRELATION_THRESHOLD = 0.50

# 熱力圖最多顯示幾個數值欄位，避免欄位過多造成圖表難以閱讀
HEATMAP_MAX_COLUMNS = 15

# 是否輸出相關係數熱力圖
SAVE_CORRELATION_HEATMAP = True

# 唯一值比例判斷的最小樣本數（樣本太少時唯一值比例不具參考性）
MIN_SAMPLE_FOR_UNIQUE_RATE = 30

# 資料特徵摘要的提醒門檻
SUMMARY_HIGH_CARDINALITY_LIMIT = 20
SUMMARY_IMBALANCE_RATIO_LIMIT = 4

# 可選：使用者可依領域自行設定欄位合理範圍。
# 不需要設定時保持空字典。
# 格式範例：
# DOMAIN_RANGES = {
#     "age": (0, 120),
#     "temperature": (30, 45),
# }
DOMAIN_RANGES = {}


def get_datetime_series(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(series, errors="coerce")


def describe_readable_type(series, is_date=False):
    """將 Python / pandas dtype 轉換為易於理解的資料類型說明。"""
    if pd.api.types.is_bool_dtype(series):
        return "布林值"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "日期時間"
    if pd.api.types.is_integer_dtype(series):
        return "整數"
    if pd.api.types.is_float_dtype(series):
        return "浮點數"
    if isinstance(series.dtype, pd.CategoricalDtype):
        return "類別"
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        if is_date:
            return "文字／疑似日期時間"
        return "文字/類別"
    return "其他類型"


# ============================================================
# 3. 各章節診斷函式
# ============================================================

def check_basic_and_missing(df, report, row_count):
    """① 資料基本資訊、缺失值與偽缺失值檢查"""
    section(report, "① 資料基本資訊、缺失值與偽缺失值檢查")

    # 1.1 欄位基本資訊表
    report.write("\n[1.1] 欄位基本資訊表")
    basic_rows = []
    for idx, col in enumerate(df.columns, start=1):
        series = df[col]
        non_null = int(series.notna().sum())
        unique_cnt = int(series.nunique(dropna=True))
        basic_rows.append([
            idx,
            col,
            str(series.dtype),
            describe_readable_type(series),
            f"{non_null:,}",
            f"{unique_cnt:,}",
        ])

    report.write(
        format_table(
            [
                "#",
                "欄位名稱",
                "dtype",
                "類型",
                "非缺失",
                "唯一值",
            ],
            basic_rows,
            ["right", "left", "left", "left", "right", "right"],
        )
    )

    # 1.2 缺失值統計表
    report.write("\n[1.2] 缺失值統計表")
    missing_count = df.isna().sum()
    missing_rate = df.isna().mean()
    missing_rows = []

    for col in df.columns:
        count = int(missing_count[col])
        rate = float(missing_rate[col] * 100)
        if count > 0:
            if rate >= HIGH_MISSING_THRESHOLD * 100:
                status = f"高缺失 (>= {HIGH_MISSING_THRESHOLD:.0%})：需確認欄位重要性與缺失原因"
            else:
                status = "一般缺失：可依語意評估刪列、統計補值或保留缺失"
            missing_rows.append([col, f"{count:,}", f"{rate:.2f}%", status])

    if missing_rows:
        report.write(
            format_table(
                [
                    "欄位名稱",
                    "缺失筆數",
                    "缺失比例",
                    "診斷與處理提示",
                ],
                missing_rows,
                ["left", "right", "right", "left"],
            )
        )
    else:
        report.write("診斷結果：未發現 pandas 可辨識的標準缺失值（NaN / None / NaT）。")

    # 1.3 文字型偽缺失值統計表（完整分布）
    report.write("\n[1.3] 文字型偽缺失值檢查表（僅提示，不自動轉換）")
    pseudo_rows = []

    for col in df.select_dtypes(include=["object", "string"]).columns:
        raw_series = df[col].dropna().astype(str)
        stripped = raw_series.str.strip()
        stripped_lower = stripped.str.lower()
        mask = stripped_lower.isin(PSEUDO_MISSING_TOKENS)
        count = int(mask.sum())

        if count > 0:
            token_counts = (
                stripped[mask]
                .replace("", "<空白>")
                .value_counts()
            )
            token_detail = ", ".join(
                f"{k}({v:,})" for k, v in token_counts.items()
            )
            rate = safe_percent(count, row_count)
            pseudo_rows.append([col, f"{count:,}", f"{rate:.2f}%", token_detail])

    if pseudo_rows:
        report.write(
            format_table(
                [
                    "欄位名稱",
                    "疑似筆數",
                    "佔總筆數比例",
                    "偵測標記完整分布",
                ],
                pseudo_rows,
                ["left", "right", "right", "left"],
            )
        )
        report.write("提醒：請人工確認上述標記是否代表缺失，再決定是否轉為 NaN。")
    else:
        report.write("診斷結果：未發現常見的文字型偽缺失標記。")


def check_category_distribution(df, report, category_columns):
    """② 類別欄位分布、不平衡與稀少類別檢查"""
    section(report, "② 類別欄位分布與稀少類別檢查")

    if not category_columns:
        report.write("診斷結果：未辨識到明顯的類別欄位候選。")
        return

    report.write("說明：以下為依型態與唯一值數量找出的類別候選欄位（最多列出前 15 類）。")

    for col in category_columns:
        series = df[col].dropna()
        counts = series.value_counts()
        unique_count = int(series.nunique())
        non_null_len = len(series)

        report.write(f"\n欄位：{col}（非缺失：{non_null_len:,} 筆｜類別數：{unique_count:,}）")

        if len(counts) == 0:
            continue

        for value, count in counts.head(15).items():
            rate = safe_percent(int(count), non_null_len)
            report.write(f"  - {value}: {int(count):,} 筆（{rate:.2f}%）")

        if unique_count > 15:
            report.write(f"  ... 其餘 {unique_count - 15:,} 個類別已省略")

        notes = []
        rare = counts[counts / non_null_len < RARE_CATEGORY_THRESHOLD]
        if len(rare) > 0:
            notes.append(
                f"含 {len(rare)} 個稀少類別 (<{RARE_CATEGORY_THRESHOLD:.0%})，請先確認語意再決定是否合併"
            )

        if len(counts) > 1:
            largest_share = counts.iloc[0] / non_null_len
            smallest_share = counts.iloc[-1] / non_null_len
            if smallest_share > 0 and largest_share / smallest_share >= 10:
                notes.append("類別分布差異較大，留意類別不平衡")

        if notes:
            report.write(f"  診斷提醒：{'；'.join(notes)}。")


def check_numeric_and_correlation(df, report, numeric_columns, heatmap_dir=None):
    """③ 數值欄位分布、變異程度與相關性"""
    section(report, "③ 數值欄位分布、變異程度與相關性")

    if not numeric_columns:
        report.write("診斷結果：未找到可供數值分布分析的數值欄位（已排除類別候選欄位）。")
    else:
        num_rows = []
        for col in numeric_columns:
            series = df[col].replace([np.inf, -np.inf], np.nan).dropna()
            if series.empty:
                num_rows.append([col, "-", "-", "-", "-", "無有效數值"])
                continue

            mean_val = series.mean()
            med_val = series.median()
            std_val = series.std()

            # 偏態：僅在唯一值 > 2 且樣本數 >= 3 時計算，否則標示不適用
            if series.nunique() > 2 and len(series) >= 3:
                skew_val = series.skew()
                skew_str = f"{skew_val:.3f}" if pd.notna(skew_val) else "-"
            else:
                skew_val = np.nan
                skew_str = "不適用（僅2值或樣本不足）"

            notes = []
            if series.nunique() <= 1:
                notes.append("常數欄位（無變異）")
            elif std_val == 0 or (mean_val != 0 and std_val / abs(mean_val) < 0.01):
                notes.append("變異程度偏低")

            if pd.notna(skew_val) and abs(skew_val) > 1:
                notes.append("明顯偏態（可評估對數或平方根轉換）")

            if not notes:
                notes.append("分布正常")

            num_rows.append([
                col,
                f"{mean_val:.4f}",
                f"{med_val:.4f}",
                f"{std_val:.4f}",
                skew_str,
                "；".join(notes),
            ])

        report.write(
            format_table(
                [
                    "欄位名稱",
                    "平均數",
                    "中位數",
                    "標準差",
                    "偏態",
                    "診斷提醒",
                ],
                num_rows,
                ["left", "right", "right", "right", "right", "left"],
            )
        )

    # ---- 相關性 ----
    valid_numeric = [
        col for col in numeric_columns
        if df[col].nunique(dropna=True) > 1
    ]

    if len(valid_numeric) < 2:
        report.write("\n診斷結果：有效數值欄位少於 2 個，無法計算欄位間相關性。")
        return

    corr = df[valid_numeric].corr(method="pearson")
    corr_rows = []

    for i in range(len(corr.columns)):
        for j in range(i + 1, len(corr.columns)):
            value = corr.iloc[i, j]
            if pd.isna(value):
                continue

            abs_val = abs(float(value))
            if abs_val >= HIGH_CORRELATION_THRESHOLD:
                corr_rows.append([
                    corr.columns[i],
                    corr.columns[j],
                    f"{value:.3f}",
                    f"高度相關 (|r| >= {HIGH_CORRELATION_THRESHOLD:.2f})",
                ])
            elif abs_val >= MODERATE_CORRELATION_THRESHOLD:
                corr_rows.append([
                    corr.columns[i],
                    corr.columns[j],
                    f"{value:.3f}",
                    f"中度相關 ({MODERATE_CORRELATION_THRESHOLD:.2f} <= |r| < {HIGH_CORRELATION_THRESHOLD:.2f})",
                ])

    report.write("\n[3.2] Pearson 線性相關性摘要表")
    report.write(
        f"說明：僅列出 |r| >= {MODERATE_CORRELATION_THRESHOLD:.2f} 的欄位組合；"
        "未列出者皆低於此門檻。"
    )

    if corr_rows:
        report.write(
            format_table(
                [
                    "欄位 A (Column A)",
                    "欄位 B (Column B)",
                    "相關係數",
                    "相關程度",
                ],
                corr_rows,
                ["left", "left", "right", "left"],
            )
        )
        report.write(
            "提醒：高相關代表資訊可能重疊，應結合欄位意義判斷，不代表一定要刪除欄位；相關不代表因果。"
        )
    else:
        report.write(
            f"診斷結果：未發現 |r| >= {MODERATE_CORRELATION_THRESHOLD:.2f} 的相關欄位組合。"
        )

    if SAVE_CORRELATION_HEATMAP:
        generate_heatmap(df, report, valid_numeric, heatmap_dir)


def generate_heatmap(df, report, valid_numeric, heatmap_dir=None):
    """輸出相關係數熱力圖；成功與否以回傳值表示。"""
    heatmap_columns = valid_numeric[:HEATMAP_MAX_COLUMNS]
    heatmap_corr = df[heatmap_columns].corr(method="pearson")

    fig_width = max(7, min(14, len(heatmap_columns) * 0.85))
    fig_height = max(6, min(12, len(heatmap_columns) * 0.75))

    try:
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))

        sns.heatmap(
            heatmap_corr,
            annot=True,
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            fmt=".2f",
            square=True,
            linewidths=0.5,
            ax=ax,
        )

        ticks = np.arange(len(heatmap_columns)) + 0.5
        ax.set_xticks(ticks)
        ax.set_xticklabels(heatmap_columns, rotation=45, ha="right")
        ax.set_yticks(ticks)
        ax.set_yticklabels(heatmap_columns, rotation=0)
        ax.set_title("Pearson Correlation Heatmap")
        fig.tight_layout()

        if heatmap_dir is None:
            return False
        heatmap_dir = Path(heatmap_dir)
        heatmap_dir.mkdir(parents=True, exist_ok=True)
        heatmap_path = heatmap_dir / "correlation_heatmap.png"
        fig.savefig(heatmap_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

        report.write(f"圖表輸出：相關係數熱力圖已儲存至 {heatmap_path}")
        if len(valid_numeric) > HEATMAP_MAX_COLUMNS:
            report.write(
                f"提醒：數值欄位共 {len(valid_numeric)} 個，熱力圖僅顯示前 {HEATMAP_MAX_COLUMNS} 個欄位。"
            )
        return True

    except Exception as error:
        plt.close("all")
        report.write(f"提醒：熱力圖輸出失敗（{type(error).__name__}: {error}），已略過圖表。")
        return False


def check_outliers(df, report, numeric_columns):
    """④ 離群值與合理範圍檢查"""
    section(report, "④ 離群值與合理範圍檢查")

    if not numeric_columns:
        report.write("診斷結果：沒有數值欄位可供檢查（已排除類別候選欄位）。")
        return

    outlier_rows = []
    for col in numeric_columns:
        series = df[col].replace([np.inf, -np.inf], np.nan).dropna()
        if len(series) < 4:
            outlier_rows.append([col, "-", "-", "樣本數不足 (<4)，略過檢查"])
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            outlier_count = 0
        else:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_count = int(((series < lower) | (series > upper)).sum())

        outlier_rate = safe_percent(outlier_count, len(series))

        if col in DOMAIN_RANGES:
            d_min, d_max = DOMAIN_RANGES[col]
            outside_count = int(((series < d_min) | (series > d_max)).sum())
            domain_info = f"[{d_min}, {d_max}] / 超出 {outside_count:,} 筆"
            note = (
                "請確認超出範圍值為輸入錯誤或合理極端值"
                if outside_count > 0 else "符合設定範圍"
            )
        else:
            domain_info = "未設定"
            note = (
                "IQR 僅作異常線索，不代表必然錯誤"
                if outlier_count > 0 else "無 IQR 離群值"
            )

        outlier_rows.append([
            col,
            f"{outlier_count:,} ({outlier_rate:.2f}%)",
            domain_info,
            note,
        ])

    report.write(
        format_table(
            [
                "欄位名稱",
                "IQR 疑似離群值",
                "領域合理範圍",
                "診斷提醒",
            ],
            outlier_rows,
            ["left", "right", "left", "left"],
        )
    )
    if not DOMAIN_RANGES:
        report.write("提醒：若特定欄位有明確業務上下限，可於程式上方 DOMAIN_RANGES 自行設定。")


def check_richness(df, report, row_count):
    """⑤ 欄位資訊豐富度與代表性評估"""
    section(report, "⑤ 欄位資訊豐富度與代表性評估")

    richness_rows = []
    for col in df.columns:
        series = df[col]
        non_null_count = int(series.notna().sum())
        unique_count = int(series.nunique(dropna=True))
        unique_rate = safe_percent(unique_count, non_null_count)

        if non_null_count == 0:
            note = "全為缺失值，無有效資訊"
        elif unique_count == 1:
            note = "單一常數值，資訊變化有限"
        elif non_null_count >= MIN_SAMPLE_FOR_UNIQUE_RATE and unique_rate >= 95:
            note = "高唯一值比例（疑似 ID、流水號或自由文字）"
        elif non_null_count < MIN_SAMPLE_FOR_UNIQUE_RATE:
            note = f"樣本數不足 ({MIN_SAMPLE_FOR_UNIQUE_RATE})，唯一值比例不具參考性"
        else:
            note = "具備基本資訊變異度"

        richness_rows.append([
            col,
            f"{non_null_count:,}",
            f"{unique_count:,}",
            f"{unique_rate:.2f}%",
            note,
        ])

    report.write(
        format_table(
            [
                "欄位名稱",
                "非缺失數",
                "唯一值數",
                "唯一值比例",
                "診斷提醒",
            ],
            richness_rows,
            ["left", "right", "right", "right", "left"],
        )
    )


def check_date_columns(df, report, date_columns):
    """⑥ 日期欄位品質與衍生特徵提示"""
    section(report, "⑥ 日期欄位品質與衍生特徵提示")

    if not date_columns:
        report.write("診斷結果：未辨識到明顯的日期／時間欄位。")
        return

    date_rows = []
    for col in date_columns:
        parsed = get_datetime_series(df[col])
        original_non_null = int(df[col].notna().sum())
        parsed_valid = int(parsed.notna().sum())
        # 原始非空值中無法解析的筆數（若原欄位已是 datetime，此值為 0）
        invalid_count = original_non_null - parsed_valid

        if parsed_valid > 0:
            date_range = f"{parsed.min()} ~ {parsed.max()}"
        else:
            date_range = "-"

        note = (
            "部分無法解析，請檢查格式混用或異常文字"
            if invalid_count > 0
            else "可依需求衍生年、月、季、星期或時間間隔（需固定參考日期）"
        )

        date_rows.append([
            col,
            f"{parsed_valid:,}",
            f"{invalid_count:,}",
            date_range,
            note,
        ])

    report.write(
        format_table(
            [
                "欄位名稱",
                "有效日期",
                "無法解析",
                "日期範圍",
                "診斷與衍生提示",
            ],
            date_rows,
            ["left", "right", "right", "left", "left"],
        )
    )


def check_encoding_hints(df, report, category_columns):
    """⑦ 類別欄位編碼提示（不涉及模型推薦）"""
    section(report, "⑦ 類別欄位編碼提示（不涉及模型推薦）")

    if not category_columns:
        report.write("診斷結果：目前沒有辨識到類別欄位候選，因此無編碼提示。")
        return

    encode_rows = []
    for col in category_columns:
        series = df[col].dropna()
        unique_count = int(series.nunique())
        dtype_name = str(df[col].dtype)
        is_text_like = (
            pd.api.types.is_object_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
            or isinstance(df[col].dtype, pd.CategoricalDtype)
        )

        if unique_count == 2:
            suggestion = "Binary Encoding 或 One-Hot Encoding"
            check_note = "確認兩值為互斥類別，非缺失代碼"
        elif 3 <= unique_count <= 10:
            suggestion = "無序用 One-Hot；有序才用 Ordinal Encoding"
            check_note = (
                "需人工確認是否存在自然順序"
                if is_text_like else "確認數值代表類別而非連續量"
            )
        elif unique_count > 10:
            suggestion = "高基數候選（先檢查拼字與分類粒度再決定）"
            check_note = "避免直接展開過多 One-Hot 或隨意整數編號"
        else:
            suggestion = "有效類別不足"
            check_note = "先檢查欄位內容與缺失狀態"

        encode_rows.append([
            col,
            dtype_name,
            f"{unique_count:,}",
            suggestion,
            check_note,
        ])

    report.write(
        format_table(
            [
                "欄位名稱",
                "原始型態",
                "類別數",
                "編碼方向提示",
                "必要確認事項",
            ],
            encode_rows,
            ["left", "left", "right", "left", "left"],
        )
    )
    report.write(
        "提醒：Ordinal Encoding 順序必須反映真實語意，不可因文字欄位就任意編號；本項完全不涉及模型推薦。"
    )


def print_feature_summary(df, report, category_columns, numeric_columns, date_columns):
    """
    資料特徵摘要（只列事實，不推薦模型或任務類型）。
    包含樣本數、欄位型態數量、高基數類別欄位，以及類別比例過度集中的欄位。
    """
    section(report, "資料特徵摘要（事實呈現，不推薦任務或模型）")

    row_count = len(df)
    summary_rows = [
        ["樣本數", f"{row_count:,}"],
        ["數值欄位數", f"{len(numeric_columns):,}"],
        ["類別欄位數", f"{len(category_columns):,}"],
        ["日期欄位數", f"{len(date_columns):,}"],
    ]
    report.write(format_table(["項目", "數量"], summary_rows, ["left", "right"]))

    # 高基數類別欄位
    high_card = []
    for col in category_columns:
        n_unique = int(df[col].nunique(dropna=True))
        if n_unique > SUMMARY_HIGH_CARDINALITY_LIMIT:
            high_card.append((col, n_unique))

    report.write(
        f"\n高基數類別欄位（唯一值 > {SUMMARY_HIGH_CARDINALITY_LIMIT}）：{len(high_card)} 個"
    )
    for col, n_unique in high_card:
        report.write(f"  - {col}：{n_unique:,} 類")

    # 類別比例過度集中的欄位（最大類別 / 最小類別 >= 門檻）
    skewed_cat = []
    for col in category_columns:
        counts = df[col].dropna().value_counts()
        if len(counts) < 2:
            continue
        ratio = counts.iloc[0] / counts.iloc[-1]
        if ratio >= SUMMARY_IMBALANCE_RATIO_LIMIT:
            skewed_cat.append((col, float(ratio)))

    report.write(
        f"\n類別比例差距達 {SUMMARY_IMBALANCE_RATIO_LIMIT}:1 以上的欄位：{len(skewed_cat)} 個"
    )
    for col, ratio in skewed_cat:
        report.write(f"  - {col}：最大／最小類別比例 {ratio:.2f}")

    report.write(
        "說明：以上為事實呈現。Target 型態與任務類型請對照上方①、③的唯一值數與分布自行判斷。"
    )


def print_summary(report):
    """報告結語"""
    section(report, "診斷範圍與使用提醒")
    summary_rows = [
        ["1", "本程式依據匯入資料實際內容進行通用性診斷，不寫死欄位名稱。"],
        ["2", "診斷結果為異常檢查線索，不等於資料一定有錯。"],
        ["3", "所有清理、補值、轉換、合併或刪除操作均由使用者自行決定。"],
        ["4", "本程式不自動修改原始資料。"],
        ["5", "本程式不提供模型推薦、不評估模型適用性，也不訓練模型。"],
        ["6", "ML Readiness Check 屬於 Part 2；模型開發與評估屬於 Part 3。"],
    ]
    report.write(format_table(["原則 (#)", "說明"], summary_rows, ["right", "left"]))


# ============================================================
# 4. 執行流程
# ============================================================

def run_data_quality_check(df, report, source_name, output_dir=None):
    row_count, column_count = df.shape

    section(report, "資料品質診斷報告（Part 1 - Data Quality Check）")
    overview_rows = [
        ["資料檔案", source_name],
        ["檢查時間", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        ["資料筆數", f"{row_count:,}"],
        ["欄位數量", f"{column_count:,}"],
    ]
    report.write(format_table(["項目", "內容"], overview_rows, ["left", "left"]))
    report.write(
        "說明：本報告僅提供資料品質診斷與處理提示；不自動修改資料，亦不提供模型推薦或模型適用性評估。"
    )

    if row_count == 0 or column_count == 0:
        report.write("診斷結果：資料沒有可供分析的內容，無法繼續進行診斷。")
        return

    # 共用結果只計算一次，傳遞給各章節，避免重複與不一致
    category_columns = get_category_columns(df)
    numeric_columns = get_numeric_columns(df, category_columns)
    date_columns = [col for col in df.columns if is_datetime_like(df[col])]

    check_basic_and_missing(df, report, row_count)
    check_category_distribution(df, report, category_columns)
    check_numeric_and_correlation(df, report, numeric_columns, output_dir)
    check_outliers(df, report, numeric_columns)
    check_richness(df, report, row_count)
    check_date_columns(df, report, date_columns)
    check_encoding_hints(df, report, category_columns)
    print_feature_summary(df, report, category_columns, numeric_columns, date_columns)
    print_summary(report)


# ============================================================
# 5. 主程式
# ============================================================

def main():
    state = load_state()
    gate = step_gate("Part 1 資料品質診斷")
    if gate == "quit":
        print("已結束流程。")
        return
    if gate == "skip":
        print("已跳過 Part 1，輸入檔維持不變。")
        return

    input_path = choose_input(state)
    out_dir = output_dir(dataset_stem(input_path), STEP_NAME)
    report_path = out_dir / "data_quality_report.txt"
    report = ReportWriter(report_path)

    try:
        report.write("正在載入資料……")
        df = load_data(input_path)

        run_data_quality_check(
            df=df,
            report=report,
            source_name=Path(input_path).name,
            output_dir=out_dir,
        )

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