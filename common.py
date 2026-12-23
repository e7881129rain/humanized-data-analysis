"""
common.py — 三件式資料分析工具共用模組（各 Part 共同引用）

包含
1. 共用設定：通過率定義、日期年份範圍；流程狀態（輸入檔、步驟紀錄、共用設定）
2. 報告輸出：ReportWriter、section
3. 表格排版：format_table（含中文字寬處理）
4. 資料讀取與欄位判斷：load_data、is_datetime_like、get_category_columns、get_numeric_columns
5. 互動選擇：ask_choice、ask_multi_choice、ask_multi_choice_index、ask_positive_number
6. 小工具：safe_percent

使用方式
    三支程式與 common.py 放在同一資料夾，程式中以 from common import ... 引用。
    輸入檔由流程選擇（choose_input），不再寫死於程式中。

必要套件：
    python -m pip install pandas numpy openpyxl
"""

import json
import hashlib
import re
from datetime import datetime
from pathlib import Path
import unicodedata
import warnings
import threading

import numpy as np
import pandas as pd


# ============================================================
# 0. 共用設定
# ============================================================

# 資料檔路徑；相對路徑代表程式目前所在資料夾。三支程式共用此設定。

# 迴歸通過率定義（依教材第二部分）：誤差百分比 <= 25% 視為通過，通過比例需達 75% 以上
PASS_ERROR_THRESHOLD = 0.25
PASS_RATE_REQUIRED = 0.75

# 日期欄位判斷的合理年份範圍（用於排除純數字 ID 被誤判為日期）
DATE_YEAR_MIN = 1900
DATE_YEAR_MAX = 2100

# 疑似缺失的文字標記（比對前先去除前後空白並轉小寫）
PSEUDO_MISSING_TOKENS = {
    "", "na", "n/a", "null", "none", "nan",
    "unknown", "unk", "missing", "-", "--", "?",
}


# ============================================================
# 1. 報告輸出
# ============================================================

_REPORT_LOCAL = threading.local()


def start_table_sink():
    """開始目前執行緒的表格收集，避免不同報告互相混入。"""
    _REPORT_LOCAL.table_sink = []
    _REPORT_LOCAL.last_title = ""


def note_title(message):
    text = str(message).strip()
    if text and not text.startswith(("|", "+", "=")):
        _REPORT_LOCAL.last_title = text


def _safe_filename(text):
    s = re.sub(r'[\\/:*?"<>|\s]+', "_", str(text)).strip("_")
    return s[:60] or "table"


def finish_table_sink(output_dir=None):
    """把收集到的表格寫成 CSV（output_dir/tables/）。output_dir 為 None 時只清空。"""
    sink = getattr(_REPORT_LOCAL, "table_sink", None)
    _REPORT_LOCAL.table_sink = None
    if not sink or output_dir is None:
        return []
    tables_dir = Path(output_dir) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for idx, (title, headers, rows) in enumerate(sink, start=1):
        path = tables_dir / f"{idx:02d}_{_safe_filename(title)}.csv"
        pd.DataFrame(rows, columns=headers).to_csv(path, index=False, encoding="utf-8-sig")
        paths.append(str(path))
    return paths


class ReportWriter:
    """同時將報告輸出到螢幕與 TXT 檔案；表格另存 CSV（output_dir/tables/）。"""

    def __init__(self, output_path):
        self.output_path = output_path
        self.file = open(output_path, "w", encoding="utf-8")
        start_table_sink()

    def write(self, message=""):
        note_title(message)
        print(message)
        self.file.write(str(message) + "\n")
        self.file.flush()

    def close(self):
        self.file.close()
        finish_table_sink(Path(self.output_path).parent)


def section(report, title):
    report.write("\n" + "=" * 78)
    report.write(title)
    report.write("=" * 78)


# ============================================================
# 2. 表格排版
# ============================================================

def sanitize_cell_text(text):
    """清理表格儲存格中的控制字元，並統一容易造成寬度差異的符號。"""
    s = (
        str(text)
        .replace("\r\n", " ")
        .replace("\n", " ")
        .replace("\r", " ")
        .replace("\t", "    ")
    )
    replacements = {
        "≥": ">=", "≤": "<=", "↔": "<->", "…": "...",
        "—": "--", "–": "-", "（": "(", "）": ")",
        "：": ": ", "；": "; ", "／": "/", "、": ", ",
    }
    for src_ch, dst_ch in replacements.items():
        s = s.replace(src_ch, dst_ch)
    return s.strip()


def display_width(text):
    """
    計算字串在等寬字體下的顯示寬度。
    全形字元（W、F）計為 2，其餘計為 1；模糊寬度（A）不計為 2。
    """
    width = 0
    for ch in str(text):
        if unicodedata.combining(ch):
            continue
        if unicodedata.east_asian_width(ch) in ("W", "F"):
            width += 2
        else:
            width += 1
    return width


def pad_text(text, target_width, align="left"):
    """依視覺寬度補齊空白，使中英文混合欄位盡量對齊。"""
    s = str(text)
    padding = max(0, target_width - display_width(s))
    if align == "right":
        return (" " * padding) + s
    if align == "center":
        left_pad = padding // 2
        right_pad = padding - left_pad
        return (" " * left_pad) + s + (" " * right_pad)
    return s + (" " * padding)


def _md_escape(text):
    return str(text).replace("|", "\\|")


def format_table(headers, rows, alignments=None):
    """
    輸出 Markdown 表格。不靠空白對齊，任何顯示環境都不會錯位。
    若報告正在收集中，同時記下表格，報告關閉時另存 CSV。
    """
    if alignments is None:
        alignments = ["left"] * len(headers)
    clean_headers = [sanitize_cell_text(h) for h in headers]
    clean_rows = [[sanitize_cell_text(cell) for cell in row] for row in rows]
    sink = getattr(_REPORT_LOCAL, "table_sink", None)
    if sink is not None:
        sink.append((getattr(_REPORT_LOCAL, "last_title", "") or "table",
                     clean_headers, clean_rows))

    sep_map = {"right": "---:", "center": ":---:", "left": ":---"}
    lines = ["| " + " | ".join(_md_escape(h) for h in clean_headers) + " |",
             "| " + " | ".join(sep_map.get(a, ":---") for a in alignments) + " |"]
    for row in clean_rows:
        lines.append("| " + " | ".join(_md_escape(cell) for cell in row) + " |")
    return "\n" + "\n".join(lines) + "\n"


def safe_percent(numerator, denominator):
    if denominator == 0:
        return 0.0
    return numerator / denominator * 100


# ============================================================
# 3. 資料讀取與欄位判斷
# ============================================================

def load_data(file_path):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"找不到資料檔案：{path.resolve()}\n"
            "請確認輸入的檔案路徑是否正確。"
        )

    suffix = path.suffix.lower()

    if suffix == ".csv":
        last_decode_error = None
        for encoding in ("utf-8-sig", "cp950", "big5"):
            try:
                return pd.read_csv(path, encoding=encoding)
            except UnicodeDecodeError as error:
                last_decode_error = error
        raise ValueError(
            f"無法辨識 CSV 編碼：{path.name}。請另存為 UTF-8、CP950 或 Big5。"
        ) from last_decode_error

    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)

    if suffix == ".json":
        return pd.read_json(path)

    if suffix == ".parquet":
        return pd.read_parquet(path)

    raise ValueError(
        f"目前不支援 {suffix} 格式。支援格式：CSV、XLSX、XLS、JSON、Parquet。"
    )


def is_datetime_like(series):
    """
    判斷欄位是否為日期時間。
    - 原生 datetime 型態直接視為日期。
    - 文字欄位需多數可解析為日期，且排除純數字字串（避免 ID 被誤判）。
    - 解析後年份需落在 DATE_YEAR_MIN ~ DATE_YEAR_MAX 之間。
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return True

    if not (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    ):
        return False

    sample = series.dropna()
    if sample.empty:
        return False

    sample = sample.astype(str).str.strip().head(200)

    if sample.str.fullmatch(r"\d+").mean() >= 0.80:
        return False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce")

    valid = parsed.dropna()
    if valid.empty:
        return False

    years_ok = valid.dt.year.between(DATE_YEAR_MIN, DATE_YEAR_MAX).mean()
    return parsed.notna().mean() >= 0.80 and years_ok >= 0.80


def get_category_columns(df):
    """
    找出類別欄位候選：
    - 文字、類別、布林欄位一律視為類別候選
    - 數值欄位僅在唯一值數為 2~10 時視為類別候選
    """
    candidates = []

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()

        if non_null.empty:
            continue

        if (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(series)
        ):
            candidates.append(col)
            continue

        if pd.api.types.is_numeric_dtype(series):
            unique_count = non_null.nunique()
            if 2 <= unique_count <= 10:
                candidates.append(col)

    return candidates


def get_numeric_columns(df, category_columns):
    """取得數值欄位；已判定為類別候選的數值欄位與布林欄位排除在外。"""
    return [
        col for col in df.select_dtypes(include=[np.number]).columns
        if not pd.api.types.is_bool_dtype(df[col]) and col not in category_columns
    ]


# ============================================================
# 4. 互動選擇
# ============================================================

def ask_choice(prompt, options, allow_empty=False):
    """以編號單選；allow_empty=True 時可直接 Enter 略過，回傳 None。"""
    print("\n" + prompt)
    for idx, opt in enumerate(options, start=1):
        print(f"  {idx}. {opt}")
    if allow_empty:
        print("  （直接按 Enter 表示略過）")

    while True:
        raw = input("請輸入編號：").strip()
        if allow_empty and raw == "":
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        print("輸入無效，請重新輸入。")


def ask_multi_choice_index(prompt, options, allow_empty=False):
    """多選，回傳 0-based 索引。allow_empty=True 時 Enter 表示不選。"""
    print("\n" + prompt)
    for idx, opt in enumerate(options, start=1):
        print(f"  {idx}. {opt}")
    print("  （可輸入多個編號，以逗號分隔"
          + ("；直接按 Enter 表示不選）" if allow_empty else "）"))
    while True:
        raw = input("請輸入編號：").strip()
        if raw == "":
            if allow_empty:
                return []
            print("至少需選擇一項，請重新輸入。")
            continue
        try:
            nums = [int(x.strip()) for x in raw.split(",")]
        except ValueError:
            print("格式錯誤，請輸入數字並以逗號分隔。")
            continue
        if all(1 <= n <= len(options) for n in nums) and len(set(nums)) == len(nums):
            return [n - 1 for n in nums]
        print("輸入超出範圍或重複，請重新輸入。")


def ask_multi_choice(prompt, options, allow_empty=True):
    """多選，回傳選項內容的清單；allow_empty=True 時 Enter 回傳空清單。"""
    return [options[i] for i in ask_multi_choice_index(prompt, options, allow_empty)]


# ============================================================
# ID／時間欄位建議與高基數提醒（Part_b、Part 3、Part 4 共用）
# ============================================================

ID_NAME_TOKENS = {"id", "uuid", "guid", "key", "code", "iso3", "識別碼", "編號", "流水號"}


def _name_tokens(name):
    text = str(name).lower()
    for sep in (" ", "-", ".", "/", "&"):
        text = text.replace(sep, "_")
    return {token for token in text.split("_") if token}


def suggest_excluded_columns(df, columns):
    """建議預設排除的欄位（ID 與時間）。回傳 (欄位清單, {欄位: 原因})。

    規則：欄名含 ID 類詞（如 id、iso3_code、編號）；日期時間欄位；
    非數值欄位且唯一值比例 ≥ 95%（樣本數 ≥ 30，疑似 ID）。預設只是建議，使用者可以改。
    """
    suggestions, reasons = [], {}
    for col in columns:
        series = df[col]
        if _name_tokens(col) & ID_NAME_TOKENS or str(col).lower().endswith(("_id", "_code")):
            reasons[col] = "欄名像 ID"
        elif is_datetime_like(series):
            reasons[col] = "日期時間欄位"
        elif not pd.api.types.is_numeric_dtype(series):
            non_null = series.dropna()
            if len(non_null) >= 30 and non_null.nunique() / len(non_null) >= 0.95:
                reasons[col] = "唯一值幾乎等於列數（疑似 ID）"
        if col in reasons:
            suggestions.append(col)
    return suggestions, reasons


def text_columns_to_review(df, columns, limit=20):
    """非數值、非日期的欄位中，唯一值超過 limit 者，回傳 [(欄位, 唯一值數)]，提醒使用者確認。"""
    review = []
    for col in columns:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series) or is_datetime_like(series):
            continue
        count = int(series.nunique(dropna=True))
        if count > limit:
            review.append((col, count))
    return review


def ask_multi_choice_default(prompt, options, default, reasons=None):
    """多選，預設已勾選 default；Enter 採用預設，輸入編號會取代預設，輸入 0 表示都不排除。"""
    if not options:
        return []
    default = [item for item in default if item in options]
    reasons = reasons or {}
    print(prompt)
    for index, option in enumerate(options, start=1):
        mark = f"  ← 預設排除（{reasons[option]}）" if option in default else ""
        print(f"  {index}. {option}{mark}")
    while True:
        raw = input(f"請輸入編號（多個用逗號分隔）；直接 Enter 採用預設 {len(default)} 個，輸入 0 表示都不排除：").strip()
        if raw == "":
            return list(default)
        if raw == "0":
            return []
        try:
            indexes = [int(x) for x in raw.replace("，", ",").split(",") if x.strip()]
        except ValueError:
            indexes = []
        if indexes and all(1 <= i <= len(options) for i in indexes):
            return [options[i - 1] for i in dict.fromkeys(indexes)]
        print("請輸入有效的編號。")


def ask_positive_number(prompt, default, cast=float):
    """輸入大於 0 的數字；Enter 採用預設值。"""
    while True:
        raw = input(f"{prompt}（預設 {default}，直接按 Enter 採用）：").strip()
        if raw == "":
            return default
        try:
            value = cast(raw)
            if value > 0:
                return value
        except ValueError:
            pass
        print("請輸入大於 0 的數字。")


# ============================================================
# 流程狀態（第一階段）：輸入檔、各步驟輸出與每步的進行／跳過／結束
# ============================================================

_BASE_DIR = Path(__file__).resolve().parent  # 固定以程式所在資料夾為基準，不受執行時的資料夾影響
STATE_FILENAME = str(_BASE_DIR / "pipeline_state.json")
OUTPUT_ROOT = str(_BASE_DIR / "outputs")
STEP_CHOICES = ["進行", "跳過", "結束"]


def load_state(path=STATE_FILENAME):
    """讀取流程狀態；檔案不存在或格式錯誤時回傳預設值（不拋出錯誤）。"""
    default = {"input_path": None, "history": []}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return default
        data.setdefault("input_path", None)
        data.setdefault("history", [])
        return data
    except (OSError, json.JSONDecodeError):
        return default


def save_state(state, path=STATE_FILENAME):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def record_step(state, step, output_path=None, note=""):
    """記錄一步的結果（含輸出檔路徑，統一存成絕對路徑），並寫回狀態檔。"""
    if output_path is not None:
        output_path = str(Path(output_path).resolve())
    state["history"].append({
        "step": step,
        "output": str(output_path) if output_path is not None else None,
        "note": note,
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    save_state(state)
    return state


DATA_SUFFIXES = (".csv", ".xlsx", ".xls", ".json", ".parquet")


def resolve_input_path(text):
    """
    解析使用者輸入的檔案路徑：去除引號與前後空白；
    相對路徑依序在「執行時的資料夾」與「程式所在資料夾」尋找。找不到回傳 None。
    """
    raw = str(text).strip().strip('"').strip("'").strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    candidates = [p] if p.is_absolute() else [Path.cwd() / p, _BASE_DIR / p]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def list_data_files():
    """列出程式所在資料夾中可用的資料檔。"""
    return sorted(f.name for f in _BASE_DIR.iterdir()
                  if f.is_file() and f.suffix.lower() in DATA_SUFFIXES)


def locate_recorded_path(path_str):
    """
    還原狀態檔中記錄的檔案路徑。記錄的絕對路徑可能來自另一台電腦（例如 Mac 的使用者資料夾），
    因此若原路徑不存在，改找程式資料夾（或 outputs 底下）中同名的檔案。找不到回傳 None。
    """
    if not path_str:
        return None
    p = Path(path_str)
    if p.is_file():
        return p.resolve()
    # 同時支援 Windows（\\）與 Mac／Linux（/）的分隔符號，取出檔名
    file_name = re.split(r"[\\/]", str(path_str))[-1]
    if not file_name:
        return None
    local = _BASE_DIR / file_name
    if local.is_file():
        return local.resolve()
    if Path(OUTPUT_ROOT).exists():
        for found in Path(OUTPUT_ROOT).rglob(file_name):
            if found.is_file():
                return found.resolve()
    return None


def choose_input(state):
    """
    選擇本步驟要讀的輸入檔，並明確顯示來源。
    - 上次使用的檔案（可能是 Part_a 清洗後的檔）與原始檔分開記錄。
    - 選項：使用上次檔案 / 使用原始檔 / 自行輸入路徑。
    - 相對路徑可在執行資料夾或程式所在資料夾中找到；找不到時列出可用的資料檔。
    - 上次記錄的檔案已不存在時，不列為選項。
    """
    last_text = state.get("input_path")
    raw_text = state.get("raw_input_path")
    last = locate_recorded_path(last_text)
    raw = locate_recorded_path(raw_text)
    if last_text and last is None:
        print(f"（提醒：上次記錄的檔案已不存在：{last_text}）")
    if raw_text and raw is None:
        print(f"（提醒：原始檔記錄已不存在：{raw_text}）")
    if last is not None and str(last) != str(last_text):
        state["input_path"] = str(last)
    if raw is not None and str(raw) != str(raw_text):
        state["raw_input_path"] = str(raw)
    if last is not None or raw is not None:
        save_state(state)
    while True:
        if last and raw and last != raw:
            choice = ask_choice(
                "本步驟要使用哪一個輸入檔？",
                [f"上次檔案（清洗後）：{Path(last).name}",
                 f"原始檔：{Path(raw).name}",
                 "自行輸入路徑"],
            )
            if choice.startswith("上次"):
                resolved = last
            elif choice.startswith("原始"):
                resolved = raw
            else:
                resolved = resolve_input_path(input("請輸入資料檔路徑："))
        elif last or raw:
            default = last or raw
            text = input(f"請輸入資料檔路徑（直接 Enter 使用「{default}」）：").strip()
            resolved = default if not text else resolve_input_path(text)
        else:
            resolved = resolve_input_path(input("請輸入資料檔路徑："))

        if resolved is not None:
            state["input_path"] = str(resolved)
            if not state.get("raw_input_path"):
                state["raw_input_path"] = str(resolved)
            save_state(state)
            return str(resolved)
        files = list_data_files()
        hint = f"（程式資料夾中的資料檔：{'、'.join(files)}）" if files else ""
        print(f"找不到檔案，請重新輸入。{hint}")


def step_gate(step_name):
    """每一步開始前詢問：進行／跳過／結束。回傳 'run'、'skip' 或 'quit'。"""
    answer = ask_choice(f"是否進行「{step_name}」？", STEP_CHOICES)
    return {"進行": "run", "跳過": "skip", "結束": "quit"}[answer]


def ask_use_cleaned(cleaned_path):
    """Part_a 完成後詢問是否改用清理後的檔案繼續（只問一次，由呼叫端決定是否寫入狀態）。"""
    answer = ask_choice(f"是否改用清理後的檔案「{Path(cleaned_path).name}」繼續？", ["是", "否"])
    return answer == "是"


_WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
    *(f"{prefix}{digit}" for prefix in ("COM", "LPT") for digit in "¹²³"),
}
_MAX_PATH_COMPONENT_LENGTH = 80


def safe_path_component(value, fallback="dataset"):
    """將資料集名稱轉成可用於 Windows、macOS 與 Linux 的單一路徑元件。"""
    original = str(value)
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", original)
    text = text.rstrip(" .")[:_MAX_PATH_COMPONENT_LENGTH].rstrip(" .")
    if not text:
        text = fallback
    reserved_base = text.split(".", 1)[0].upper()
    if reserved_base in _WINDOWS_RESERVED_NAMES:
        text = f"_{text}"
    if text != original:
        suffix = "_" + hashlib.sha256(original.encode("utf-8", errors="surrogatepass")).hexdigest()[:12]
        text = text[:_MAX_PATH_COMPONENT_LENGTH - len(suffix)].rstrip(" .") + suffix
    return text


def dataset_stem(path):
    return safe_path_component(Path(path).stem)


def output_dir(stem, step):
    """每個資料集一個資料夾：outputs/<資料名>/<步驟>/（自動建立）。"""
    path = Path(OUTPUT_ROOT) / safe_path_component(stem) / safe_path_component(step, "step")
    path.mkdir(parents=True, exist_ok=True)
    return path


# ============================================================
# 共用設定（setup）：Target、任務類型、ID、Leakage 只選一次，之後步驟沿用
# ============================================================

def saved_setup(state, columns):
    """回傳狀態檔中可沿用的 setup；任務或 ID／Leakage 欄位不相容時回傳 None。"""
    setup = state.get("setup")
    if not isinstance(setup, dict):
        return None
    no_target_clustering = setup.get("task_type") == "clustering" and setup.get("target") is None
    if not no_target_clustering and setup.get("target") not in columns:
        return None
    used = list(setup.get("id_cols", [])) + list(setup.get("leakage_cols", []))
    if not all(c in columns for c in used):
        return None
    return setup


def save_setup(state, setup, set_by):
    """寫入共用設定，並記錄是哪一步設定的。"""
    state["setup"] = {
        **setup,
        "set_by": set_by,
        "set_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_state(state)
    return state


def ask_reuse_setup(setup):
    """詢問是否沿用已儲存的設定。回傳 True 表示沿用。"""
    ids = "、".join(setup.get("id_cols", [])) or "無"
    leak = "、".join(setup.get("leakage_cols", [])) or "無"
    task = setup.get("task_type") or "未設定"
    target = setup.get("target")
    if target is None:
        target = "無（分群）"
    answer = ask_choice(
        f"偵測到已儲存的設定（來源：{setup.get('set_by')}）\n"
        f"  Target：{target}｜任務：{task}｜ID：{ids}｜Leakage：{leak}\n"
        "是否沿用？",
        ["沿用既有設定（推薦）", "重新設定"])
    return answer.startswith("沿用")


def update_setup(state, set_by, target):
    """只更新 Target（由 Part_a 使用）。Target 改變時，舊的任務類型、ID、Leakage 一併清除。"""
    old = state.get("setup") or {}
    if old.get("target") == target:
        new = dict(old)
    else:
        new = {}
    new["target"] = target
    return save_setup(state, new, set_by)
