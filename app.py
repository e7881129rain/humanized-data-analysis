"""
資料分析工具（Streamlit 介面）
執行方式：streamlit run app.py   或雙擊 start_analysis.bat
需與 core.py、common.py 及各 part_*.py 放同一資料夾。

"""

import json
import hashlib
import html
import io
import os
import shutil
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path

import streamlit.components.v1 as components

import pandas as pd
import streamlit as st
import joblib

import core
import part_a
import part_3
import part_b
import hints
from model_params_part3 import PARAM_SCHEMA_PART3, PARAM_SCHEMA_PART5
from model_params_classification import PARAM_SCHEMA_CLASSIFICATION
from model_params_regression import PARAM_SCHEMA_REGRESSION
import part_4_classification
import part_4_regression
import progress
from common import load_data, safe_path_component  # noqa: F401  (保留，供之後擴充)

st.set_page_config(page_title="資料分析工具", layout="wide")

PAGE_HINTS = {
    "首頁：流程與注意事項": "從這裡看整體流程與注意事項。",
    "Part 1 資料品質診斷": "先診斷資料品質，右側列出建議。不修改資料。",
    "Part_a 資料清洗": "依 Part 1 的提醒逐題清洗，完成後可選擇後續是否改用清洗後資料。",
    "Part_b 切分與標準化": "設定切分與轉換縮放，產生訓練檔與測試檔給 Part 3、4 使用。",
    "Part 2 ML 準備度檢查": "檢查資料是否適合機器學習（可選）。",
    "Part 3 模型比較": "比較多個模型，建議使用 Part_b 的切分。",
    "Part 4 正式訓練": "用 Part_b 輸出的檔案正式訓練模型。",
    "Part 5 決策樹": "產出可解讀的決策規則（可選）。",
    "Part 6 新資料預測": "選擇 Part 4 已訓練的模型，對新資料產生預測。",
    "資料與報告管理": "管理原始與清洗後資料、比對兩份資料差異，並整理分析成果。",
    "歷史報告庫": "從 outputs 資料夾選取並檢視先前保存的分析報告。",
}


FONT_SCALES = {"標準": 1.0, "大": 1.2, "特大": 1.4}

TRANSFORM_CHOICES = {"不轉換": "none", "取自然對數 ln": "log",
                     "取平方根": "sqrt", "取倒數 1/x": "reciprocal"}
SCALE_CHOICES = {"不縮放（樹模型）": "none", "Z 分數（線性、SVM、K-Means）": "zscore",
                 "最小-最大 0 到 1（神經網路）": "minmax",
                 "最小-最大 0.1 到 0.9": "minmax_0.1_0.9",
                 "最小-最大 0.2 到 0.8": "minmax_0.2_0.8",
                 "X ÷ 訓練集最大值": "divmax"}
SPLIT_CHOICES = {"8:2（測試集 20%）": 0.2, "7:3（測試集 30%）": 0.3}
TASKS = {"分類（classification）": "classification", "迴歸（regression）": "regression",
         "分群（clustering）": "clustering"}
SUPERVISED_TASKS = {k: v for k, v in TASKS.items() if v != "clustering"}
SUPPORTED_DATA_EXTENSIONS = ["csv", "xlsx", "xls", "json", "parquet"]

FLOW_GUIDE = """
**建議流程（由上到下）**

1. **Part 1 資料品質診斷**：先看資料結構、缺失、離群值、相關性（不修改資料）。
2. **Part_a 資料清洗**：逐題決定清理方式（每題附偵測依據）。清洗完成後，可選擇後續步驟是否改用清洗後的資料。
3. **Part 2 ML 準備度檢查**（可選）：判斷目前資料適合哪些模型方向。
4. **Part_b 切分與標準化**：產生訓練檔與測試檔。**之後的 Part 3、4 建議都用這份切分**，結果才能比較。
5. **Part 3 模型比較**：比較多個模型的訓練與測試表現。
6. **Part 4 正式訓練**：選定模型後，正式訓練並輸出測試結果。
7. **Part 5 決策樹**（可選）：產出可解讀的規則，適合管理決策。
8. **Part 6 新資料預測**（可選）：選擇已訓練模型，對新資料產生預測。
9. **資料與報告管理**：管理原始與清洗後資料、比對兩份資料差異，並整理歷次成果。

**共通注意事項**
- 分類與迴歸會沿用共用 Target；分群不需要 Target，未排除的欄位都會作為特徵。
- 測試集只用來做最後評估，**不可用來挑選參數或模型**；否則結果會偏樂觀。
- 偵測到的異常只是提示，不等於資料一定有錯，請結合欄位意義判斷。
"""

PAGES = [
    "首頁：流程與注意事項",
    "Part 1 資料品質診斷",
    "Part_a 資料清洗",
    "Part 2 ML 準備度檢查",
    "Part_b 切分與標準化",
    "Part 3 模型比較",
    "Part 4 正式訓練",
    "Part 5 決策樹",
    "Part 6 新資料預測",
    "資料與報告管理",
    "歷史報告庫",
]

HISTORY_PAGE = "歷史報告庫"
MANAGEMENT_PAGE = "資料與報告管理"
OUTPUTS_ROOT = Path(__file__).resolve().parent / "outputs"


def workspace_state_file(workspace_id):
    return OUTPUTS_ROOT / "web" / str(workspace_id) / "workspace_state.json"


def dataset_workspace_id(filename, fingerprint):
    return safe_path_component(f"{Path(filename).stem}_{fingerprint[:12]}")


class SavedUpload:
    """讓工作區保存的來源檔可沿用現有上傳讀取流程。"""
    def __init__(self, path, name=None):
        self.path = Path(path)
        self.name = name or self.path.name

    def getvalue(self):
        return self.path.read_bytes()

    def getbuffer(self):
        return memoryview(self.getvalue())


def discover_saved_datasets():
    records = []
    if not OUTPUTS_ROOT.is_dir():
        return records
    for manifest in (OUTPUTS_ROOT / "web").glob("*/source.json"):
        try:
            record = json.loads(manifest.read_text(encoding="utf-8"))
            path = Path(record["path"]).resolve()
            path.relative_to(OUTPUTS_ROOT.resolve())
            if path.is_file() and path.suffix.lower().lstrip(".") in SUPPORTED_DATA_EXTENSIONS:
                stat = path.stat()
                records.append({**record, "kind": "original", "kind_label": "原始資料",
                                "path": str(path), "manifest": str(manifest),
                                "size_bytes": stat.st_size, "modified": stat.st_mtime})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    for manifest in (OUTPUTS_ROOT / "web").glob("*/cleaned_datasets/*/dataset.json"):
        try:
            record = json.loads(manifest.read_text(encoding="utf-8"))
            tombstone = (manifest.parent.parent.parent / "cleaned_datasets" /
                         ".deleted_runs" / f"{manifest.parent.name}.json")
            if tombstone.exists():
                continue
            path = Path(record["path"]).resolve()
            path.relative_to(OUTPUTS_ROOT.resolve())
            if path.is_file() and path.suffix.lower().lstrip(".") in SUPPORTED_DATA_EXTENSIONS:
                stat = path.stat()
                records.append({**record, "kind": "cleaned", "kind_label": "清洗後資料",
                                "path": str(path), "manifest": str(manifest),
                                "size_bytes": stat.st_size, "modified": stat.st_mtime})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    # 兼容更新前已完成的網頁清洗結果，納入所有仍存在的 Part_a 輸出資料。
    for path in (OUTPUTS_ROOT / "web").glob("*/part_a_*/cleaned_data.csv"):
        try:
            path = path.resolve()
            path.relative_to(OUTPUTS_ROOT.resolve())
            if (not path.is_file() or path.name != "cleaned_data.csv"
                    or not path.parent.name.startswith("part_a_")):
                continue
            workspace_dir = path.parent.parent
            copied_manifest = (workspace_dir / "cleaned_datasets" /
                               path.parent.name / "dataset.json")
            tombstone = (workspace_dir / "cleaned_datasets" / ".deleted_runs" /
                         f"{path.parent.name}.json")
            if copied_manifest.exists() or tombstone.exists():
                continue
            stat = path.stat()
            try:
                source_name = json.loads((workspace_dir / "source.json").read_text(
                    encoding="utf-8")).get("name", "")
            except (OSError, ValueError, TypeError):
                source_name = ""
            if not source_name:
                try:
                    saved = json.loads((workspace_dir / "workspace_state.json").read_text(
                        encoding="utf-8"))
                    source_name = saved.get("cleaned", {}).get("source", "")
                except (OSError, ValueError, TypeError):
                    source_name = ""
            records.append({
                "name": f"{Path(source_name).stem or path.parent.name}_cleaned.csv",
                "source_name": source_name,
                "kind": "cleaned_legacy", "kind_label": "清洗後資料",
                "path": str(path), "manifest": "",
                "saved_at": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
                "size_bytes": stat.st_size, "modified": stat.st_mtime,
            })
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(records, key=lambda item: item.get("saved_at", ""), reverse=True)


def persist_uploaded_source(uploaded_file):
    """將使用者已上傳來源檔保存於其資料工作區，以供日後選回。"""
    content = uploaded_file.getvalue()
    fingerprint = hashlib.sha256(content).hexdigest()
    if fingerprint in st.session_state.get("_deleted_source_fingerprints", set()):
        return False
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix.lstrip(".") not in SUPPORTED_DATA_EXTENSIONS:
        return False
    workspace_id = dataset_workspace_id(uploaded_file.name, fingerprint)
    folder = OUTPUTS_ROOT / "web" / workspace_id
    folder.mkdir(parents=True, exist_ok=True)
    source_path = folder / f"source{suffix}"
    manifest = folder / "source.json"
    if not source_path.exists():
        source_path.write_bytes(content)
    if not manifest.exists():
        manifest.write_text(json.dumps({"name": uploaded_file.name,
                                        "fingerprint": fingerprint,
                                        "path": str(source_path),
                                        "saved_at": datetime.now().isoformat(timespec="seconds")},
                                       ensure_ascii=False, indent=2), encoding="utf-8")
    return True


def persist_cleaned_dataset(df, source_name, workspace_id, run_id):
    """將清洗結果另存為獨立資料集，避免刪除分析報告時一併移除。"""
    if not workspace_id or not run_id:
        return None
    run_folder_name = safe_path_component(str(run_id))
    workspace_dir = OUTPUTS_ROOT / "web" / str(workspace_id)
    tombstone = workspace_dir / "cleaned_datasets" / ".deleted_runs" / f"{run_folder_name}.json"
    if tombstone.exists():
        return None
    folder = workspace_dir / "cleaned_datasets" / run_folder_name
    folder.mkdir(parents=True, exist_ok=True)
    cleaned_name = f"{Path(source_name).stem}_cleaned.csv"
    data_path = folder / cleaned_name
    manifest = folder / "dataset.json"
    if not data_path.exists():
        df.to_csv(data_path, index=False, encoding="utf-8-sig")
    if not manifest.exists():
        manifest.write_text(json.dumps({
            "name": cleaned_name,
            "source_name": source_name,
            "path": str(data_path),
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "fingerprint": dataframe_fingerprint(df),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    return data_path


def mark_cleaned_dataset_deleted(workspace_dir, run_id):
    folder_name = safe_path_component(str(run_id))
    marker = (Path(workspace_dir) / "cleaned_datasets" / ".deleted_runs" /
              f"{folder_name}.json")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"run_id": folder_name,
                                  "deleted_at": datetime.now().isoformat(timespec="seconds")},
                                 ensure_ascii=False, indent=2), encoding="utf-8")


def _restore_workspace(workspace_id):
    """恢復工作區欄位設定與最近成果索引。"""
    path = workspace_state_file(workspace_id)
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    restored = {"setup": saved.get("setup", {}), "results": {}}
    restored["_saved_pa_progress"] = saved.get("pa_progress")
    for step, item in saved.get("results", {}).items():
        out_dir = Path(item.get("output_dir", ""))
        report_path = out_dir / "report.txt"
        if not out_dir.is_dir() or not report_path.is_file():
            continue
        result = {"report_text": report_path.read_text(encoding="utf-8"),
                  "output_dir": str(out_dir),
                  "images": [str(p) for p in sorted(out_dir.glob("*.png"))]}
        csv_path = out_dir / "model_comparison_table.csv"
        if csv_path.exists():
            result["csv_path"] = str(csv_path)
        restored["results"][step] = {
            "result": result, "title": item.get("title", step),
            "full_title": item.get("full_title", item.get("title", step)),
            "html": "<!doctype html><meta charset='utf-8'><pre>" +
                    html.escape(result["report_text"]) + "</pre>",
        }
    saved_partb = saved.get("partb", {})
    if saved_partb:
        train_path_text = saved_partb.get("train_path")
        train_path = Path(train_path_text) if train_path_text else None
        test_path_text = saved_partb.get("test_path")
        test_path = Path(test_path_text) if test_path_text else None
        if train_path is not None and train_path.is_file():
            train_df = _read_saved_table(train_path)
            restored["partb"] = {
                "train": train_df,
                "test": (_read_saved_table(test_path)
                         if test_path is not None and test_path.is_file()
                         else pd.DataFrame(columns=train_df.columns)),
                "choices": saved_partb.get("choices", {}),
                "source_fingerprint": saved_partb.get("source_fingerprint"),
                "preprocessing": saved_partb.get("preprocessing", {}),
            }
    saved_cleaned = saved.get("cleaned", {})
    cleaned_path = Path(saved_cleaned.get("path", ""))
    if cleaned_path.is_file():
        restored.update({"cleaned_df": _read_saved_table(cleaned_path),
                         "cleaned_target": saved_cleaned.get("target"),
                         "cleaned_source": saved_cleaned.get("source"),
                         "use_cleaned": bool(saved_cleaned.get("use_cleaned", False))})
    return restored


def _read_saved_table(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        for encoding in ("utf-8-sig", "utf-8", "cp950", "big5"):
            try:
                return pd.read_csv(path, encoding=encoding)
            except UnicodeDecodeError:
                continue
        raise ValueError(f"無法讀取保存的 CSV：{path.name}")
    return read_uploaded_data(type("SavedUpload", (), {
        "name": path.name, "getvalue": lambda self: path.read_bytes()
    })())


@st.cache_data(show_spinner=False, max_entries=8)
def read_saved_dataset_cached(path, modified, size_bytes):
    """依檔案時間與大小快取管理頁面所讀取的資料集。"""
    return _read_saved_table(path)


def compare_saved_dataframes(left, right, key_columns):
    """比較欄位結構、鍵值列及共同欄位的儲存格差異。"""
    left_columns = list(left.columns)
    right_columns = list(right.columns)
    common_columns = [column for column in left_columns if column in set(right_columns)]
    schema = {
        "左側獨有欄位": [column for column in left_columns if column not in set(right_columns)],
        "右側獨有欄位": [column for column in right_columns if column not in set(left_columns)],
        "共同欄位": common_columns,
        "欄位型別不同": [
            {"欄位": column, "左側型別": str(left[column].dtype),
             "右側型別": str(right[column].dtype)}
            for column in common_columns if str(left[column].dtype) != str(right[column].dtype)
        ],
    }
    if not key_columns:
        if not common_columns:
            return {"schema": schema, "method": "無共同欄位", "error":
                    "兩份資料沒有相同欄位，無法比較資料列內容。"}
        left_hashes = pd.util.hash_pandas_object(left[common_columns], index=False).to_numpy()
        right_hashes = pd.util.hash_pandas_object(right[common_columns], index=False).to_numpy()
        left_counts = pd.Series(left_hashes).value_counts()
        right_counts = pd.Series(right_hashes).value_counts()
        all_hashes = set(left_counts.index) | set(right_counts.index)
        left_only_count = sum(max(int(left_counts.get(value, 0) - right_counts.get(value, 0)), 0)
                              for value in all_hashes)
        right_only_count = sum(max(int(right_counts.get(value, 0) - left_counts.get(value, 0)), 0)
                               for value in all_hashes)
        left_excess = {value: max(int(left_counts.get(value, 0) - right_counts.get(value, 0)), 0)
                       for value in all_hashes}
        right_excess = {value: max(int(right_counts.get(value, 0) - left_counts.get(value, 0)), 0)
                        for value in all_hashes}
        removed_indices, added_indices = [], []
        for index, value in enumerate(left_hashes):
            if left_excess.get(value, 0):
                removed_indices.append(index)
                left_excess[value] -= 1
        for index, value in enumerate(right_hashes):
            if right_excess.get(value, 0):
                added_indices.append(index)
                right_excess[value] -= 1
        return {"schema": schema, "method": "整列比對（忽略列順序）",
                "left_only_count": left_only_count, "right_only_count": right_only_count,
                "changed_cells": pd.DataFrame(),
                "removed_rows": left.iloc[removed_indices][common_columns].copy(),
                "added_rows": right.iloc[added_indices][common_columns].copy()}

    for frame_name, frame in (("左側", left), ("右側", right)):
        if frame[key_columns].isna().any().any():
            return {"schema": schema, "error": f"{frame_name}資料的比對鍵含空值，請改選其他欄位。"}
        if frame.duplicated(key_columns).any():
            return {"schema": schema,
                    "error": f"{frame_name}資料的比對鍵不唯一，請改選能唯一識別資料列的欄位組合。"}

    merged = left.merge(right, how="outer", on=key_columns, suffixes=("__左側", "__右側"),
                        indicator=True, validate="one_to_one")
    left_only = merged[merged["_merge"] == "left_only"]
    right_only = merged[merged["_merge"] == "right_only"]
    both = merged[merged["_merge"] == "both"]
    changes = []
    compared_columns = [column for column in common_columns if column not in key_columns]
    for column in compared_columns:
        left_values = both[f"{column}__左側"]
        right_values = both[f"{column}__右側"]
        left_objects = left_values.astype("object")
        right_objects = right_values.astype("object")
        equal = left_objects.eq(right_objects).fillna(False) | (
            left_objects.isna() & right_objects.isna())
        for row_index in both.index[~equal]:
            row = {key: both.at[row_index, key] for key in key_columns}
            row.update({"欄位": column, "左側值": both.at[row_index, f"{column}__左側"],
                        "右側值": both.at[row_index, f"{column}__右側"]})
            changes.append(row)

    def unmatched_records(frame, source_columns, side_suffix):
        rename = {}
        selected_columns = []
        for column in source_columns:
            merged_column = (column if column in key_columns or column not in common_columns
                             else f"{column}__{side_suffix}")
            if merged_column in frame.columns:
                selected_columns.append(merged_column)
                rename[merged_column] = column
        return frame[selected_columns].rename(columns=rename).copy()

    return {
        "schema": schema, "method": f"依欄位比對：{', '.join(map(str, key_columns))}",
        "left_only_count": len(left_only), "right_only_count": len(right_only),
        "changed_cells": pd.DataFrame(changes),
        "removed_rows": unmatched_records(left_only, left_columns, "左側"),
        "added_rows": unmatched_records(right_only, right_columns, "右側"),
    }


def _persist_workspace(workspace_id):
    """保存設定與成果索引；來源檔由 persist_uploaded_source 單獨管理。"""
    if not workspace_id:
        return
    results = {}
    for step, item in st.session_state.get("results", {}).items():
        out_dir = item.get("result", {}).get("output_dir")
        if out_dir and Path(out_dir).is_dir():
            results[step] = {"output_dir": out_dir, "title": item.get("title"),
                             "full_title": item.get("full_title")}
    path = workspace_state_file(workspace_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{threading.get_ident()}.tmp")
    pa_state = st.session_state.get("pa") or {}
    pa_dir = Path(pa_state.get("output_dir", ""))
    cleaned_path = pa_dir / "cleaned_data.csv"
    cleaned_meta = ({"path": str(cleaned_path), "target": pa_state.get("target"),
                     "source": pa_state.get("source"),
                     "use_cleaned": bool(st.session_state.get("use_cleaned", False))}
                    if cleaned_path.is_file() else {})
    pa_progress = st.session_state.get("_saved_pa_progress")
    if pa_state and pa_state.get("result") is None and pa_state.get("answers") is not None:
        pa_progress = {"source": pa_state.get("source"), "target": pa_state.get("target"),
                       "answers": pa_state.get("answers", []),
                       "draft": st.session_state.get(f"pa_input_{pa_state.get('n', 0)}")}
    temporary.write_text(json.dumps({"setup": st.session_state.get("setup", {}),
                                     "results": results,
                                     "cleaned": cleaned_meta,
                                     "pa_progress": pa_progress,
                                     "partb": ({"train_path": st.session_state["results"].get("partb", {}).get("result", {}).get("train_path"),
                                                "test_path": st.session_state["results"].get("partb", {}).get("result", {}).get("test_path"),
                                                "choices": st.session_state["partb"].get("choices", {}),
                                                "source_fingerprint": st.session_state["partb"].get("source_fingerprint"),
                                                "preprocessing": st.session_state["partb"].get("preprocessing", {})}
                                               if st.session_state.get("partb") else {})},
                                    ensure_ascii=False, indent=2),
                         encoding="utf-8")
    os.replace(temporary, path)


def discover_saved_reports():
    """列出網頁版與命令列版 outputs 目錄中的文字報告。"""
    if not OUTPUTS_ROOT.is_dir():
        return []
    paths = set(OUTPUTS_ROOT.rglob("*.txt")) | set(OUTPUTS_ROOT.rglob("*.md"))
    reports = []
    for path in paths:
        if not path.is_file():
            continue
        # Part_a 的 report.txt 與 cleaning_log.txt 是相同內容，清單只列一份。
        if path.name == "cleaning_log.txt" and (path.parent / "report.txt").exists():
            continue
        try:
            stat = path.stat()
            modified = stat.st_mtime
            relative = path.relative_to(OUTPUTS_ROOT)
        except OSError:
            continue
        label = f"{relative.parent / path.name}｜{datetime.fromtimestamp(modified):%Y-%m-%d %H:%M}"
        reports.append({"path": str(path), "label": label, "modified": modified,
                        "size_bytes": stat.st_size, "relative": str(relative)})
    return sorted(reports, key=lambda item: item["modified"], reverse=True)


def format_bytes(size):
    size = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024


def saved_dataset_time(record):
    value = record.get("saved_at")
    try:
        return datetime.fromisoformat(str(value)).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return datetime.fromtimestamp(record["modified"]).strftime("%Y-%m-%d %H:%M")


def folder_size_bytes(folder):
    total = 0
    for path in Path(folder).rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return total


def safe_output_child(path):
    """只允許操作 outputs 目錄內的檔案或資料夾。"""
    root = OUTPUTS_ROOT.resolve()
    candidate = Path(path).resolve()
    try:
        relative = candidate.relative_to(root)
    except ValueError:
        return None
    return candidate if relative.parts else None


def delete_saved_source(record):
    source = safe_output_child(record.get("path", ""))
    manifest = safe_output_child(record.get("manifest", ""))
    if (source is None or manifest is None or manifest.name != "source.json"
            or source.parent != manifest.parent or not source.is_file()):
        raise ValueError("原始資料路徑不符合安全刪除條件。")
    source.unlink()
    manifest.unlink(missing_ok=True)


def delete_saved_dataset(record):
    """刪除來源資料或獨立保存的清洗資料，不移除其餘分析成果。"""
    if record.get("kind") == "original":
        delete_saved_source(record)
        return
    source = safe_output_child(record.get("path", ""))
    if record.get("kind") == "cleaned_legacy":
        if (source is None or source.name != "cleaned_data.csv"
                or not source.parent.name.startswith("part_a_")
                or not (source.parent / "cleaning_steps.json").is_file()
                or not ((source.parent.parent / "workspace_state.json").is_file()
                        or (source.parent.parent / "source.json").is_file())
                or not source.is_file()):
            raise ValueError("舊版清洗資料路徑不符合安全刪除條件。")
        mark_cleaned_dataset_deleted(source.parent.parent, source.parent.name)
        source.unlink()
        return
    manifest = safe_output_child(record.get("manifest", ""))
    if (source is None or manifest is None or manifest.name != "dataset.json"
            or source.parent != manifest.parent or source.name != record.get("name")
            or "cleaned_datasets" not in source.parts or not source.is_file()):
        raise ValueError("清洗資料路徑不符合安全刪除條件。")
    mark_cleaned_dataset_deleted(manifest.parent.parent.parent, manifest.parent.name)
    source.unlink()
    manifest.unlink(missing_ok=True)
    try:
        source.parent.rmdir()
    except OSError:
        pass


def delete_report_output(report_path):
    report = safe_output_child(report_path)
    if report is None or not report.is_file():
        raise ValueError("報告路徑不符合安全刪除條件。")
    folder = report.parent
    if (folder == OUTPUTS_ROOT.resolve() or (folder / "source.json").exists()
            or (folder / "workspace_state.json").exists()):
        raise ValueError("無法確認該次成果資料夾，未刪除任何檔案。")
    shutil.rmtree(folder)
    return folder


def forget_deleted_output(folder):
    folder = Path(folder).resolve()

    def belongs_to_deleted_run(output_dir):
        if not output_dir:
            return False
        try:
            Path(output_dir).resolve().relative_to(folder)
            return True
        except ValueError:
            return False

    for store in [st.session_state.get("results", {})]:
        for step, item in list(store.items()):
            if belongs_to_deleted_run(item.get("result", {}).get("output_dir")):
                store.pop(step, None)
                if step == "partb":
                    st.session_state["partb"] = None
    for workspace in st.session_state.get("_dataset_workspaces", {}).values():
        store = workspace.get("results", {})
        for step, item in list(store.items()):
            result = item.get("result", {})
            if belongs_to_deleted_run(result.get("output_dir")):
                store.pop(step, None)
                if step == "partb":
                    workspace["partb"] = None
    if belongs_to_deleted_run(st.session_state.get("history_report_to_view")):
        st.session_state.pop("history_report_to_view", None)


def discover_saved_models():
    """列出 outputs 中由 Part 4 保存的模型 artifact。"""
    if not OUTPUTS_ROOT.is_dir():
        return []
    models = []
    for path in OUTPUTS_ROOT.rglob("*.joblib"):
        try:
            modified = path.stat().st_mtime
            relative = path.relative_to(OUTPUTS_ROOT)
        except OSError:
            continue
        models.append({
            "path": str(path),
            "label": f"{relative}｜{datetime.fromtimestamp(modified):%Y-%m-%d %H:%M}",
            "modified": modified,
        })
    return sorted(models, key=lambda item: item["modified"], reverse=True)


def _open_history_report():
    selected_path = st.session_state.get("history_report_choice")
    if selected_path:
        st.session_state["history_report_to_view"] = selected_path
        st.session_state["page_nav"] = HISTORY_PAGE


history_reports = discover_saved_reports()
history_report_labels = {item["path"]: item["label"] for item in history_reports}
sidebar_report_labels = {}
step_labels = {"part1": "Part 1 品質診斷", "part_a": "Part A 資料清洗",
               "part_b": "Part B 特徵處理", "part2": "Part 2 準備度檢查",
               "part3": "Part 3 建模前分析", "part4": "Part 4 模型訓練",
               "part5": "Part 5 決策樹", "prediction": "Part 6 新資料預測"}
for item in history_reports:
    report_path = Path(item["path"])
    relative = report_path.relative_to(OUTPUTS_ROOT)
    # 網頁版工作區有來源 manifest，可用真正檔名取代內部雜湊工作區 ID。
    if len(relative.parts) >= 4 and relative.parts[0] == "web":
        workspace_dir = OUTPUTS_ROOT / "web" / relative.parts[1]
        try:
            source_name = json.loads((workspace_dir / "source.json").read_text(
                encoding="utf-8")).get("name")
        except (OSError, ValueError, TypeError):
            source_name = None
        dataset_name = source_name or relative.parts[1]
        step_name = relative.parts[2].split("_")[0]
    else:
        dataset_name = relative.parts[0] if len(relative.parts) > 1 else relative.parent.name
        step_name = relative.parent.name.split("_")[0]
    step_label = step_labels.get(step_name, step_name)
    run_part = relative.parent.name
    if step_name == "part4" and "classification" in run_part:
        step_label = "Part 4 分類模型"
    elif step_name == "part4" and "regression" in run_part:
        step_label = "Part 4 迴歸模型"
    timestamp = datetime.fromtimestamp(item["modified"]).strftime("%Y-%m-%d %H:%M")
    sidebar_report_labels[item["path"]] = f"{dataset_name}｜{step_label}｜{timestamp}"
if st.session_state.get("history_report_choice") not in set(history_report_labels):
    st.session_state.pop("history_report_choice", None)

if "setup" not in st.session_state:
    st.session_state["setup"] = {}
if "partb" not in st.session_state:
    st.session_state["partb"] = None
for widget_key in st.session_state.pop("_pending_management_widget_clear", []):
    st.session_state.pop(widget_key, None)


def _clear_ui_session():
    """清除本次網頁工作階段；outputs 中的保存檔案不受影響。"""
    st.session_state.clear()


with st.sidebar:
    st.header("資料與頁面")
    font_label = st.selectbox("文字大小", list(FONT_SCALES.keys()), index=0,
                              key="font_size")
    st.caption("頁面操作")
    running_jobs = any(
        isinstance(job, dict) and job.get("status") == "running"
        for job in st.session_state.get("_jobs", {}).values()
    )
    refresh_col, clear_col = st.columns(2)
    with refresh_col:
        if st.button("重新整理", help="重新執行目前頁面", use_container_width=True,
                     key="refresh_current_page"):
            st.rerun()
    with clear_col:
        st.button("清空頁面", help="重設本次工作階段，不刪除已保存的檔案",
                  use_container_width=True, key="clear_current_page",
                  on_click=_clear_ui_session, disabled=running_jobs)
    if running_jobs:
        st.caption("背景工作執行中，完成後才能清空頁面狀態。")
    st.divider()
    saved_datasets = discover_saved_datasets()
    data_mode = st.radio("資料來源", ["上傳新資料", "選擇已保存資料"],
                         index=1 if saved_datasets else 0,
                         key="data_source_mode", horizontal=True)
    if data_mode == "上傳新資料":
        uploaded = st.file_uploader("原始資料（CSV／Excel／JSON／Parquet）",
                                   type=SUPPORTED_DATA_EXTENSIONS, key="raw")
        if uploaded is not None:
            try:
                if persist_uploaded_source(uploaded):
                    st.caption(f"已保存完整檔名：{uploaded.name}；可日後從「已保存資料」選回。")
                else:
                    st.caption(f"「{uploaded.name}」的保存副本已刪除；清除上傳後再上傳即可重新保存。")
            except OSError as error:
                st.warning(f"來源檔未能保存：{error}")
    elif saved_datasets:
        saved_options = {item["path"]: item for item in saved_datasets}
        if st.session_state.get("saved_dataset_choice") not in saved_options:
            st.session_state.pop("saved_dataset_choice", None)
        selected_saved = st.selectbox(
            "已保存的資料", list(saved_options),
            format_func=lambda path: (
                f"{saved_options[path]['name']} · "
                f"{format_bytes(saved_options[path]['size_bytes'])} · "
                f"{saved_dataset_time(saved_options[path])}"
            ),
            key="saved_dataset_choice")
        saved_record = saved_options[selected_saved]
        uploaded = SavedUpload(selected_saved, saved_record["name"])
        st.caption(f"完整檔名：{saved_record['name']}")
    else:
        uploaded = None
        st.info("目前沒有保存的資料檔。上傳資料後會保存於本機 outputs/web 工作區。")
    if uploaded is None:
        st.session_state["_deleted_source_fingerprints"] = set()
    st.caption("資料保存在此程式的 outputs/web 工作區，供後續選取與恢復分析。")
    st.divider()
    page = st.radio("步驟", PAGES, label_visibility="collapsed", key="page_nav")
    st.caption(PAGE_HINTS.get(page, ""))
    st.divider()
    st.subheader("歷史報告庫")
    if history_reports:
        st.caption(f"已找到 {len(history_reports)} 份保存的報告")
        history_query = st.text_input("搜尋報告", key="history_report_search",
                                      placeholder="輸入檔名、資料夾或日期")
        visible_reports = [item for item in history_reports
                           if history_query.casefold() in
                           f"{item['label']} {item['path']}".casefold()]
        visible_paths = [item["path"] for item in visible_reports]
        if st.session_state.get("history_report_choice") not in set(visible_paths):
            st.session_state.pop("history_report_choice", None)
        if visible_paths:
            st.selectbox(
                "選擇舊報告", [None] + visible_paths,
                format_func=lambda path: ("選擇一份報告" if path is None
                                          else sidebar_report_labels[path]),
                key="history_report_choice",
            )
            selected_history_path = st.session_state.get("history_report_choice")
            if selected_history_path:
                st.caption(f"已選報告：{Path(selected_history_path).relative_to(OUTPUTS_ROOT)}")
            st.button("開啟所選報告", on_click=_open_history_report,
                      disabled=not st.session_state.get("history_report_choice"),
                      use_container_width=True)
        else:
            st.caption("沒有符合搜尋條件的報告。")
        st.caption("可直接在選單內輸入文字搜尋；完整檔名與路徑可在「資料與報告管理」查看。")
    else:
        st.caption("尚無保存報告；完成分析後，報告會出現在這裡。")


def reset_dataset_state():
    """清除依賴目前原始資料的分析結果與欄位選擇。"""
    state_keys = (
        "setup", "cleaned_df", "cleaned_target", "cleaned_source", "use_cleaned",
        "pa", "p1", "partb", "results", "partb_editor_base",
        "partb_editor_revision", "partb_editor_schema", "partb_apply_scale",
        "_saved_pa_progress",
    )
    for key in state_keys:
        st.session_state.pop(key, None)

    # 這些欄位選擇可能不再存在於新資料的欄位清單中。
    widget_keys = (
        "target_select", "pa_target", "pa_use_check", "p1_source", "partb_apply_scale",
        "partb_apply_scale_button", "p4_target", "p4_task", "p4_confirm",
        "shared_target", "shared_task_type", "shared_task_type_supervised",
        "shared_id_cols", "shared_leakage_cols",
    )
    for key in widget_keys:
        st.session_state.pop(key, None)
    for key in list(st.session_state):
        if key.startswith(("pa_input_", "p3_", "partb_editor_")):
            st.session_state.pop(key, None)


def read_uploaded_csv(uploaded_file):
    """讀取常見 UTF-8 與繁體中文 Windows CSV 編碼。"""
    content = uploaded_file.getvalue()
    last_decode_error = None
    for encoding in ("utf-8-sig", "utf-8", "cp950", "big5"):
        try:
            return pd.read_csv(io.BytesIO(content), encoding=encoding)
        except UnicodeDecodeError as error:
            last_decode_error = error
    raise ValueError(
        "無法辨識 CSV 編碼。請將檔案另存為 UTF-8，或確認是否為 Big5／CP950 編碼。"
    ) from last_decode_error


def read_uploaded_data(uploaded_file):
    """讀取網頁支援的 CSV、Excel、JSON 與 Parquet 檔案。"""
    suffix = Path(uploaded_file.name).suffix.lower()
    content = uploaded_file.getvalue()
    if suffix == ".csv":
        return read_uploaded_csv(uploaded_file)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(io.BytesIO(content))
    if suffix == ".json":
        return pd.read_json(io.BytesIO(content))
    if suffix == ".parquet":
        return pd.read_parquet(io.BytesIO(content))
    raise ValueError("不支援此檔案格式。請使用 CSV、XLSX、XLS、JSON 或 Parquet。")


def dataframe_fingerprint(df):
    """為目前資料內容產生指紋，供檢查 Part_b 是否仍對應本次分析資料。"""
    digest = hashlib.sha256()
    digest.update(repr(list(df.columns)).encode("utf-8"))
    digest.update(repr([str(dtype) for dtype in df.dtypes]).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(df, index=True, categorize=True).values.tobytes())
    return digest.hexdigest()


def partb_mismatches(partb, df, target, task_type, id_cols, leakage_cols):
    """列出 Part_b 結果與目前資料／模型設定不一致的項目。"""
    choices = partb.get("choices", {})
    mismatches = []
    if partb.get("source_fingerprint") != dataframe_fingerprint(df):
        mismatches.append("資料內容（原始／清洗後資料已變更）")
    if choices.get("target") != target:
        mismatches.append("Target")
    if choices.get("task_type") != task_type:
        mismatches.append("任務類型")
    if set(choices.get("id_cols", [])) != set(id_cols):
        mismatches.append("ID 欄位")
    if set(choices.get("leakage_cols", [])) != set(leakage_cols):
        mismatches.append("Leakage 欄位")
    return mismatches


def switch_dataset_workspace(previous_fingerprint, next_fingerprint):
    """切換資料時保存舊分析狀態，並還原曾使用過的資料狀態。"""
    state_keys = (
        "setup", "cleaned_df", "cleaned_target", "cleaned_source", "use_cleaned",
        "pa", "p1", "partb", "results", "partb_editor_base",
        "partb_editor_revision", "partb_editor_schema", "partb_apply_scale",
        "_saved_pa_progress",
    )
    workspaces = st.session_state.setdefault("_dataset_workspaces", {})
    if previous_fingerprint is not None:
        workspaces[previous_fingerprint] = {
            key: st.session_state[key] for key in state_keys if key in st.session_state
        }

    reset_dataset_state()
    restored = workspaces.get(next_fingerprint, {}) if next_fingerprint is not None else {}
    for key, value in restored.items():
        st.session_state[key] = value
    st.session_state.setdefault("setup", {})
    st.session_state.setdefault("partb", None)


uploaded_fingerprint = (hashlib.sha256(uploaded.getbuffer()).hexdigest()
                        if uploaded is not None else None)
workspace_id = (dataset_workspace_id(uploaded.name, uploaded_fingerprint)
                if uploaded is not None else None)
previous_fingerprint = st.session_state.get("_dataset_fingerprint")
if previous_fingerprint != uploaded_fingerprint:
    switch_dataset_workspace(previous_fingerprint, uploaded_fingerprint)
    st.session_state["_dataset_fingerprint"] = uploaded_fingerprint
    if uploaded_fingerprint is not None:
        restored = _restore_workspace(workspace_id)
        for key, value in restored.items():
            if key not in st.session_state or not st.session_state[key]:
                st.session_state[key] = value


_scale = FONT_SCALES[font_label]
st.markdown(f"""<style>
div[data-testid="stColumn"]:has(.st-key-hints_panel) {{ position: sticky; top: 4rem; align-self: flex-start; }}
div:has(> .st-key-hints_panel) {{ position: sticky; top: 4rem; align-self: flex-start; }}
.st-key-hints_panel {{ max-height: calc(100vh - 6rem); overflow-y: auto; }}
[data-testid="stMarkdownContainer"] table {{ display: block; overflow-x: auto; max-width: 100%; }}
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] td,
[data-testid="stMarkdownContainer"] th,
[data-testid="stWidgetLabel"] p,
[data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] label p,
[data-testid="stDownloadButton"] button p,
[data-testid="stButton"] button p {{ font-size: {_scale}rem !important; }}
</style>""", unsafe_allow_html=True)

upload_error = None
if uploaded is not None:
    try:
        uploaded_df = read_uploaded_data(uploaded)
    except Exception as error:
        uploaded_df = None
        upload_error = f"資料檔讀取失敗：{type(error).__name__}: {error}"
        st.error(upload_error)
else:
    uploaded_df = None
cleaned_df = st.session_state.get("cleaned_df")
use_cleaned = (st.session_state.get("use_cleaned", False) and cleaned_df is not None
               and uploaded is not None and st.session_state.get("cleaned_source") == uploaded.name)
raw_df = cleaned_df if use_cleaned else uploaded_df
if raw_df is not None:
    with st.sidebar:
        source_text = (f"清洗後資料（{uploaded.name}）" if use_cleaned
                       else f"原始檔（{uploaded.name}）")
        st.info(f"目前資料來源：{source_text}\n\n列數 {len(raw_df):,}；欄數 {raw_df.shape[1]:,}")


def suggested_id_columns(columns):
    """以常見欄名提示 ID 欄位；使用者仍可在多選欄位中修改。"""
    id_tokens = {"id", "uuid", "guid", "識別碼", "編號"}
    suggestions = []
    for column in columns:
        normalized = str(column).lower().replace("-", "_").replace(" ", "_")
        if any(token in id_tokens for token in normalized.split("_")):
            suggestions.append(column)
    return suggestions


def shared_setup_widgets(df, need_task=True, need_id=True, task_options=None):
    """共用設定（Target、任務、ID、Leakage）：選一次，之後步驟沿用。"""
    saved = st.session_state["setup"]
    cols = list(df.columns)
    setup = {}
    task_key = None
    if need_task:
        choices = task_options or SUPERVISED_TASKS
        labels = list(choices.keys())
        task_label_by_value = {value: label for label, value in choices.items()}
        current = task_label_by_value.get(saved.get("task_type"), labels[0])
        task_key = "shared_task_type" if "clustering" in choices.values() else "shared_task_type_supervised"
        if task_key not in st.session_state:
            st.session_state[task_key] = current
        setup["task_type"] = choices[st.radio(
            "任務類型", labels, index=labels.index(current), horizontal=True, key=task_key,
        )]
    if setup.get("task_type") == "clustering":
        target = None
        st.info("分群不需要 Target；未排除的欄位都會作為分群特徵。")
    else:
        if "shared_target" not in st.session_state or st.session_state["shared_target"] not in cols:
            st.session_state["shared_target"] = (
                saved.get("target") if saved.get("target") in cols else cols[0]
            )
        target = st.selectbox("Target（Y）欄位", cols, key="shared_target")
        warn_target_mismatch(target)
    setup["target"] = target
    feature_pool = [c for c in cols if c != target]
    if need_id:
        if "shared_id_cols" not in st.session_state:
            initial_ids = saved.get("id_cols")
            if initial_ids is None:
                initial_ids = suggested_id_columns(feature_pool)
            st.session_state["shared_id_cols"] = [c for c in initial_ids if c in feature_pool]
        else:
            st.session_state["shared_id_cols"] = [
                c for c in st.session_state["shared_id_cols"] if c in feature_pool
            ]
        setup["id_cols"] = st.multiselect(
            "ID 欄位（不作為特徵）", feature_pool, key="shared_id_cols",
        )
        remaining = [c for c in feature_pool if c not in setup["id_cols"]]
        if "shared_leakage_cols" not in st.session_state:
            st.session_state["shared_leakage_cols"] = [
                c for c in saved.get("leakage_cols", []) if c in remaining
            ]
        else:
            st.session_state["shared_leakage_cols"] = [
                c for c in st.session_state["shared_leakage_cols"] if c in remaining
            ]
        setup["leakage_cols"] = st.multiselect(
            "疑似 Leakage 欄位（不作為特徵）", remaining, key="shared_leakage_cols",
        )
    else:
        setup["id_cols"], setup["leakage_cols"] = [], []
    if st.button("儲存為共用設定"):
        st.session_state["setup"] = dict(setup)
        task = setup.get("task_type")
        if task in {"classification", "regression", "clustering"}:
            task_labels = {value: label for label, value in TASKS.items()}
            for key in ("shared_task_type", "shared_task_type_supervised"):
                is_unsupported_clustering = (
                    key == "shared_task_type_supervised" and task == "clustering"
                )
                if key != task_key and not is_unsupported_clustering:
                    st.session_state[key] = task_labels[task]
        st.success("已儲存，之後步驟會沿用。")
    return setup


def _is_rule(s):
    s = s.strip()
    return len(s) >= 10 and set(s) == {"="}


def to_md(text):
    """把報告文字轉成 Markdown：
    ===/標題/=== 轉成小標題；單獨的 === 分隔線略過；
    一般文字行尾補兩個空白換行；表格行保持原樣。"""
    lines = text.split("\n")
    out = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if _is_rule(s):
            if i + 2 < len(lines) and _is_rule(lines[i + 2]) and lines[i + 1].strip():
                out += ["", "### " + lines[i + 1].strip(), ""]
                i += 3
                continue
            i += 1
            continue
        if not s or s.startswith("|"):
            out.append(lines[i])
        else:
            out.append(lines[i] + "  ")
        i += 1
    return "\n".join(out)


def ensure_output_archive(output_dir):
    """把本次輸出目錄打包一次；之後直接重用，避免反覆壓縮模型檔。"""
    output_path = Path(output_dir)
    archive_path = output_path / "完整成果.zip"
    if archive_path.exists():
        return archive_path
    temporary_archive = output_path / ".完整成果.zip.tmp"
    with zipfile.ZipFile(temporary_archive, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=1) as archive:
        for file_path in sorted(output_path.rglob("*")):
            if file_path.is_file() and file_path not in (archive_path, temporary_archive):
                archive.write(file_path, file_path.relative_to(output_path))
    os.replace(temporary_archive, archive_path)
    return archive_path


def show_report(result, title="報告"):
    st.subheader(title)
    out_dir = result.get("output_dir")
    tables_dir = Path(out_dir) / "tables" if out_dir else None
    if out_dir and Path(out_dir).is_dir():
        output_path = Path(out_dir)
        st.caption(f"本次成果已保存於：{output_path}")
        archive_path = ensure_output_archive(output_path)
        st.download_button(
            "下載本次完整成果（ZIP）", archive_path.read_bytes(),
            file_name=archive_path.name, mime="application/zip",
            key=f"download_archive_{output_path.resolve()}",
        )
    if tables_dir is not None and tables_dir.is_dir():
        csv_files = sorted(tables_dir.glob("*.csv"))
        if csv_files:
            st.markdown("**表格下載（CSV，Excel 可直接開啟）**")
            cols = st.columns(3)
            for i, csv_file in enumerate(csv_files):
                with cols[i % 3]:
                    st.download_button(csv_file.stem, csv_file.read_bytes(),
                                       file_name=csv_file.name, mime="text/csv",
                                       key=f"dl_{csv_file}")
    st.markdown(to_md(result["report_text"]))
    for img in result.get("images", []):
        st.image(img)


def render_hints(items, title="建議與提醒"):
    st.markdown(f"#### {title}")
    if not items:
        st.success("目前沒有需要特別處理的項目。")
        return
    for level, text in items:
        if level == "warn":
            st.warning(text)
        else:
            st.info(text)


def _pa_answer(q, key):
    """把畫面上的答案轉成 part_a.interview 需要的格式。"""
    value = st.session_state.get(key)
    kind = q["kind"]
    if kind == "multi_index":
        return [q["labels"].index(x) for x in (value or [])]
    if kind == "multi_names":
        return list(value or [])
    if kind == "yes_no":
        return value == "是"
    return value


def _pa_advance(pa, answer=None, start=False):
    """送出一題的答案，前進到下一題；全部問完時保存結果。"""
    gen = pa["gen"]
    if not start:
        pa.setdefault("answers", []).append(answer)
    try:
        q = next(gen) if start else gen.send(answer)
        while q["kind"] == "info":
            q = gen.send(None)
        pa["q"] = q
    except StopIteration as stop:
        pa["q"] = None
        pa["result"] = stop.value
    pa["n"] += 1


def _pa_submit():
    pa = st.session_state["pa"]
    _pa_advance(pa, _pa_answer(pa["q"], f"pa_input_{pa['n']}"))


def _resume_pa_progress(saved_progress, source_df, source_name):
    """依保存的答案重播 interview generator，回到尚未完成的題目。"""
    if (not saved_progress or saved_progress.get("source") != source_name
            or not isinstance(saved_progress.get("answers"), list)):
        return None
    generator = part_a.interview(source_df, saved_progress.get("target"))
    state = {"gen": generator, "source": source_name, "target": saved_progress.get("target"),
             "df_before": source_df.copy(), "q": None, "n": 0, "result": None,
             "answers": [], "output_dir": None}

    def advance(answer=None, start=False):
        try:
            question = next(generator) if start else generator.send(answer)
            while question["kind"] == "info":
                question = generator.send(None)
            state["q"] = question
        except StopIteration as stop:
            state["q"] = None
            state["result"] = stop.value
        state["n"] += 1

    advance(start=True)
    for answer in saved_progress["answers"]:
        state["answers"].append(answer)
        if state["result"] is not None:
            break
        advance(answer)
    return state


def _pa_set_use():
    st.session_state["use_cleaned"] = bool(st.session_state.get("pa_use_check", False))


def _pa_show_result(pa):
    work, steps, log = pa["result"]
    if not pa.get("output_dir"):
        pa["output_dir"] = str(core.new_persistent_output_dir("part_a", workspace_id))
    output_path = Path(pa["output_dir"])
    rep = core.MemoryReport(output_path)
    part_a.write_log(rep, log, pa["df_before"], work, pa["target"])
    work.to_csv(output_path / "cleaned_data.csv", index=False, encoding="utf-8-sig")
    saved_cleaned_path = persist_cleaned_dataset(
        work, pa["source"], workspace_id, output_path.name)
    (output_path / "cleaning_steps.json").write_text(
        json.dumps(steps, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (output_path / "cleaning_log.txt").write_text(rep.text(), encoding="utf-8")
    st.subheader("清洗結果")
    before_n = len(pa["df_before"])
    if before_n and len(work) / before_n < 0.5:
        st.error(f"清洗後只剩 {len(work):,} 列（原始 {before_n:,} 列，剩 {len(work) / before_n:.0%}）。"
                 "請檢查下方清理紀錄中的刪除步驟是否正確，必要時重新清洗。")
    stem = Path(pa["source"]).stem
    st.download_button("下載清洗後資料（CSV）", work.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{stem}_cleaned.csv", mime="text/csv")
    st.download_button("下載清理紀錄（TXT）", rep.text().encode("utf-8"),
                       file_name=f"{stem}_cleaning_log.txt", mime="text/plain")
    archive_path = ensure_output_archive(output_path)
    st.caption(f"清洗成果已保存於：{output_path}")
    if saved_cleaned_path:
        st.caption("清洗後資料已另存至「資料與報告管理」，之後可選取或與其他資料比對。")
    st.download_button("下載本次完整成果（ZIP）", archive_path.read_bytes(),
                       file_name=archive_path.name, mime="application/zip",
                       key=f"download_archive_{output_path.resolve()}")
    st.markdown(to_md(rep.text()))
    st.session_state["cleaned_df"] = work
    st.session_state["cleaned_target"] = pa["target"]
    # 共用 Target 跟著 Part_a 的設定走，後續步驟不必再手動改
    st.session_state["setup"] = {**st.session_state.get("setup", {}), "target": pa["target"]}
    st.session_state["cleaned_source"] = pa["source"]
    st.checkbox("後續步驟改用清洗後的資料（推薦）", value=st.session_state.get("use_cleaned", False),
                key="pa_use_check", on_change=_pa_set_use)
    st.caption("勾選即生效，不需要重新清洗。取消勾選則後續步驟使用原始檔。"
               "上方「目前資料來源」會顯示目前實際使用的資料。")


def report_to_html(md_text, title):
    """把 to_md 產生的 Markdown 轉成獨立 HTML（表格與標題保留），給瀏覽器另開。"""
    import html as _html
    import re as _re

    def cells(row):
        inner = row.strip()
        if inner.startswith("|"):
            inner = inner[1:]
        if inner.endswith("|"):
            inner = inner[:-1]
        return [c.strip().replace("\\|", "|") for c in _re.split(r"(?<!\\)\|", inner)]

    body, lines, i = [], md_text.split("\n"), 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            head = cells(rows[0])
            html_rows = ["<tr>" + "".join(f"<th>{_html.escape(c)}</th>" for c in head) + "</tr>"]
            for r in rows[2:]:
                html_rows.append("<tr>" + "".join(f"<td>{_html.escape(c)}</td>" for c in cells(r)) + "</tr>")
            body.append("<table>" + "".join(html_rows) + "</table>")
            continue
        if s.startswith("### "):
            body.append(f"<h2>{_html.escape(s[4:])}</h2>")
        elif s:
            body.append(f"<p>{_html.escape(s)}</p>")
        i += 1
    css = """body{font-family:'Microsoft JhengHei','PingFang TC',sans-serif;max-width:1100px;
margin:24px auto;padding:0 16px;line-height:1.7;color:#222}
table{border-collapse:collapse;margin:12px 0;width:100%}
th,td{border:1px solid #ccc;padding:6px 10px;text-align:left;vertical-align:top}
th{background:#f2f2f2}h1{font-size:1.5rem}h2{font-size:1.25rem;margin-top:28px;border-bottom:2px solid #444}"""
    return (f"<!doctype html><html lang='zh-Hant'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{_html.escape(title)}</title><style>{css}</style></head><body>"
            f"<h1>{_html.escape(title)}</h1>" + "\n".join(body) + "</body></html>")


def data_source_text():
    """各頁共用：說明本頁實際使用的資料。"""
    if use_cleaned:
        return f"本頁使用資料：清洗後資料（{uploaded.name} 經 Part_a 清洗），列數 {len(raw_df):,}、欄數 {raw_df.shape[1]:,}"
    return f"本頁使用資料：原始檔 {uploaded.name}，列數 {len(raw_df):,}、欄數 {raw_df.shape[1]:,}"


def open_report_button(html_doc, label="在新視窗開啟報告"):
    """按一下在新的瀏覽器分頁開啟獨立報告；每按一次開一個新分頁（瀏覽器會擋自動彈出，所以需要點擊）。"""
    payload = json.dumps(html_doc, ensure_ascii=False).replace("</", "<\\/")
    components.html(f"""
<button id="open-report" style="padding:8px 16px;border:1px solid #888;border-radius:6px;background:#262730;color:#fff;cursor:pointer;font-size:15px;">{label}</button>
<script>
const reportHtml = {payload};
document.getElementById("open-report").onclick = function () {{
  const w = window.open("", "_blank");
  if (!w) {{ alert("瀏覽器擋下了彈出視窗，請允許此網站開啟彈出視窗後再按一次。"); return; }}
  w.document.open(); w.document.write(reportHtml); w.document.close();
}};
</script>""", height=56)


def manual_button(key):
    """下載操作手冊（與 app.py 放同一資料夾的 操作說明.html）。"""
    manual = Path(__file__).resolve().parent / "操作說明.html"
    if manual.exists():
        open_report_button(manual.read_text(encoding="utf-8"), label="在新視窗開啟操作手冊")
    else:
        st.caption("找不到「操作說明.html」，請放在 app.py 同一個資料夾。")


def remember_report(step, result, title):
    """把執行結果存在工作階段，換頁後可以再看，並能在新分頁開啟。"""
    full_title = f"{title}｜{uploaded.name}｜{datetime.now():%H:%M:%S}"
    store = st.session_state.setdefault("results", {})
    store[step] = {"result": result, "title": title, "full_title": full_title,
                   "html": report_to_html(to_md(result["report_text"]), full_title)}


def show_remembered(step):
    """顯示該步驟最近一次的結果（包含開新視窗按鈕）。"""
    item = st.session_state.get("results", {}).get(step)
    if item:
        st.divider()
        st.caption(f"最近一次結果：{item['full_title']}")
        open_report_button(item["html"])
        show_report(item["result"], item["title"])


# ---- 背景任務：長時間訓練在背景執行，換頁不會中斷，回來可看結果 ----
GRID_CONFIRM_FITS = 150  # 預計訓練次數超過此值，需先勾選確認


def _job_store():
    """每個 Streamlit 工作階段各自保存背景任務。"""
    return st.session_state.setdefault("_jobs", {})


def job_busy():
    return any(j["status"] == "running" for j in _job_store().values())


def start_job(step, title, fn, *args, **kwargs):
    job = {"status": "running", "started": time.time(), "title": title,
           "source_fingerprint": st.session_state.get("_dataset_fingerprint"),
           "progress": {"done": 0, "total": 0, "message": "準備中", "last": time.time()}}
    _job_store()[step] = job

    def work():
        progress.bind(job["progress"])
        try:
            job["result"] = fn(*args, **kwargs)
            job["status"] = "done"
        except Exception as error:
            job["error"] = f"{type(error).__name__}: {error}"
            job["status"] = "error"
        finally:
            progress.unbind()

    threading.Thread(target=work, daemon=True).start()


def job_panel(step):
    """顯示背景任務狀態；完成後把結果存入 results，供換頁後查看。"""
    job = _job_store().get(step)
    if not job:
        return
    if job.get("source_fingerprint") != st.session_state.get("_dataset_fingerprint"):
        return
    if job["status"] == "running":
        snap = progress.snapshot(job["progress"])
        now = time.time()
        st.info(f"{job['title']} 執行中（已花 {int(now - job['started'])} 秒）。"
                "可以切換到其他頁面，任務會在背景繼續；回來按「重新整理狀態」。")
        if snap["total"]:
            st.progress(min(snap["done"] / snap["total"], 1.0))
            st.caption(f"進度：{min(snap['done'], snap['total'])} / {snap['total']}　"
                       f"目前：{snap['message']}　（距上一步 {int(now - snap['last'])} 秒）")
        st.caption("提示：GridSearch 每個模型內部不另外顯示進度，只會在模型之間更新。"
                   "若「距上一步」的秒數持續變大且很久沒更新，才可能是卡住。")
        if st.button("重新整理狀態", key=f"refresh_{step}"):
            st.rerun()
    elif job["status"] == "error":
        st.error(f"執行失敗：{job['error']}")
        job["status"] = "consumed"
    elif job["status"] == "done":
        remember_report(step, job["result"], job["title"])
        job["status"] = "consumed"


def slow_warning(rows, selected):
    """資料量大或含 SVM／神經網路時，事先提醒可能很慢。"""
    heavy = [n for n in selected if any(k in n for k in ("SVC", "SVR", "DNN", "MLP"))]
    if (heavy and rows > 5000) or rows > 50000:
        names = "、".join(heavy) if heavy else "所選模型"
        st.warning(f"資料有 {rows:,} 列，{names} 訓練時間可能較長（數分鐘以上）。"
                   "執行後可切換頁面，任務會在背景繼續。")


def grid_cv_folds(task, y_train):
    """依訓練資料估計 GridSearchCV 可用的折數。"""
    if task != "classification":
        return min(5, len(pd.Series(y_train).dropna()))
    counts = pd.Series(y_train).value_counts(dropna=True)
    if counts.empty:
        return 0
    return min(5, int(counts.min()))


def grid_fit_count(task, selected, folds=5):
    """估計 GridSearchCV 總訓練次數（每組參數乘以實際折數）。"""
    module = part_4_regression if task == "regression" else part_4_classification
    catalog = module.make_catalog()
    total = 0
    for name in selected:
        size = 1
        for values in catalog.get(name, {}).get("grid", {}).values():
            size *= len(values)
        total += size * folds
    return total


def p3_param_input(task, name, spec):
    """依參數定義產生輸入元件，回傳參數值。"""
    key = f"p3_{task}_{name}_{spec['name']}"
    label = f"{spec['name']}：{spec.get('label', '')}"
    kind = spec["kind"]
    if kind == "tuple":
        default_text = ",".join(str(x) for x in spec["default"])
        raw = st.text_input(label, value=default_text, key=key)
        try:
            parts = tuple(int(x) for x in raw.replace("，", ",").split(",") if x.strip())
            if parts and all(p > 0 for p in parts):
                return parts
        except ValueError:
            pass
        st.warning(f"「{spec['name']}」格式不對，請輸入如 64,32 或 100（正整數，用逗號分隔）。暫時使用預設值 {default_text}。")
        return spec["default"]
    if kind == "choice":
        return st.selectbox(label, spec["choices"], index=spec["choices"].index(spec["default"]), key=key)
    if kind == "none_int":
        unlimited = st.checkbox(f"{label}（不限制）", value=spec["default"] is None, key=key + "_unlimited")
        if unlimited:
            return None
        return int(st.number_input(label, min_value=int(spec["min"]), max_value=int(spec["max"]),
                                   value=int(spec["default"] or spec["min"]), step=1, key=key))
    if kind == "int":
        return int(st.number_input(label, min_value=int(spec["min"]), max_value=int(spec["max"]),
                                   value=int(spec["default"]), step=1, key=key))
    return float(st.number_input(label, min_value=float(spec["min"]), max_value=float(spec["max"]),
                                 value=float(spec["default"]), format="%.6g", key=key))


def target_sources():
    """各步驟目前記下的 Target：Part_a、Part_b、共用設定。"""
    found = {}
    if st.session_state.get("cleaned_target"):
        found["Part_a"] = st.session_state["cleaned_target"]
    partb = st.session_state.get("partb")
    if partb:
        found["Part_b"] = partb["choices"]["target"]
    saved = st.session_state.get("setup", {}).get("target")
    if saved:
        found["共用設定"] = saved
    return found


def warn_target_mismatch(current):
    """目前選的 Target 與先前步驟不同時，跳出提醒。"""
    diff = {k: v for k, v in target_sources().items() if v != current}
    if diff:
        detail = "、".join(f"{k}＝「{v}」" for k, v in diff.items())
        st.warning(f"目前選的 Target 是「{current}」，但先前步驟用的是 {detail}。"
                   "Target 不同時結果不能直接比較，請確認是否要改用同一個欄位。")


def need_data():
    if raw_df is None:
        st.info("請先在左側上傳 CSV、Excel、JSON 或 Parquet 資料檔。")
        return False
    return True


# ------------------------------------------------------------
if page.startswith("首頁"):
    st.title("資料分析工具")
    manual_button("manual_home")
    st.markdown(FLOW_GUIDE)

elif page.startswith("Part 1"):
    st.title("Part 1 資料品質診斷")
    st.markdown("**注意**：只診斷、不修改資料；異常僅為線索，請依欄位意義判斷。"
                "清洗或標準化後可以再跑一次，與前次結果比較。")
    if need_data():
        p1 = st.session_state.get("p1")
        if p1 is None or p1["file"] != uploaded.name:
            p1 = {"file": uploaded.name, "items": {}}
            st.session_state["p1"] = p1
        original_label = f"原始檔（{uploaded.name}）"
        sources = {original_label: uploaded_df}
        if cleaned_df is not None and st.session_state.get("cleaned_source") == uploaded.name:
            sources[f"Part_a 清洗後（{uploaded.name}）"] = cleaned_df
        partb = st.session_state.get("partb")
        if partb is not None:
            sources[f"Part_b 訓練集（標準化後，{uploaded.name}）"] = partb["train"]
        old_source_labels = {
            "原始檔": original_label,
            "Part_a 清洗後": f"Part_a 清洗後（{uploaded.name}）",
            "Part_b 訓練集（標準化後）": f"Part_b 訓練集（標準化後，{uploaded.name}）",
        }
        for old_label, new_label in old_source_labels.items():
            if old_label in p1["items"] and new_label not in p1["items"]:
                p1["items"][new_label] = p1["items"].pop(old_label)
        if st.session_state.get("p1_source") not in sources:
            st.session_state.pop("p1_source", None)
        choice = st.selectbox("要診斷哪一份資料", list(sources.keys()), key="p1_source")
        st.caption(f"來源檔完整名稱：{uploaded.name}")
        df_sel = sources[choice]
        left, right = st.columns([3, 2])
        with right:
            with st.container(border=True, key="hints_panel"):
                render_hints(hints.part1_hints(df_sel), f"建議與提醒（{choice}）")
        with left:
            st.caption(f"目前診斷：{choice}，列數 {len(df_sel):,}、欄數 {df_sel.shape[1]:,}")
            if st.button("執行完整診斷", type="primary"):
                with st.spinner("診斷中……"):
                    result = core.run_part1(df_sel, f"{uploaded.name}（{choice}）",
                                            workspace_id=workspace_id)
                title = f"Part 1 報告｜{choice}｜{uploaded.name}｜{datetime.now():%H:%M:%S}"
                report_html = report_to_html(to_md(result["report_text"]), title)
                p1["items"][choice] = {
                    "report_text": result["report_text"],
                    "output_dir": result["output_dir"],
                    "images": [result["heatmap_path"]] if result["heatmap_path"] else [],
                    "metrics": hints.summary_metrics(df_sel),
                    "title": title,
                    "html": report_html,
                }
            item = p1["items"].get(choice)
            if item:
                open_report_button(item["html"])
                show_report(item, f"報告：{choice}")
            else:
                st.info("尚未執行完整診斷。按上方按鈕產生報告。")
            if len(p1["items"]) >= 2:
                st.markdown("#### 前後比較（各次完整診斷的摘要）")
                table = pd.DataFrame({label: it["metrics"] for label, it in p1["items"].items()})
                st.dataframe(table, use_container_width=True)

elif page.startswith("Part_a"):
    st.title("Part_a 資料清洗")
    st.markdown("**注意**：每一題都依偵測結果詢問，偵測只是提示，請依欄位意義判斷。"
                "清洗不會覆蓋原始檔，結果另存為新檔。")
    if uploaded_df is None:
        st.info("請先在左側上傳 CSV、Excel、JSON 或 Parquet 資料檔。")
    else:
        pa = st.session_state.get("pa")
        if pa is None and st.session_state.get("_saved_pa_progress"):
            progress_state = st.session_state.pop("_saved_pa_progress")
            pa = _resume_pa_progress(progress_state, uploaded_df, uploaded.name)
            if pa is not None:
                st.session_state["pa"] = pa
                if progress_state.get("draft") is not None:
                    st.session_state[f"pa_input_{pa['n']}"] = progress_state["draft"]
        if pa is None or pa["source"] != uploaded.name:
            target = st.selectbox("Target（Y）欄位", list(uploaded_df.columns), key="pa_target")
            warn_target_mismatch(target)
            if st.button("開始逐題清洗", type="primary"):
                pa = {"gen": part_a.interview(uploaded_df, target), "source": uploaded.name,
                      "df_before": uploaded_df.copy(), "target": target,
                      "q": None, "n": 0, "result": None, "answers": []}
                _pa_advance(pa, start=True)
                st.session_state["pa"] = pa
                st.rerun()
        elif pa["result"] is not None:
            _pa_show_result(pa)
        else:
            q = pa["q"]
            st.markdown(f"**第 {pa['n'] + 1} 題**")
            if q.get("table"):
                st.dataframe(pd.DataFrame(q["table"]), hide_index=True, use_container_width=True)
            if q.get("column"):
                findings = hints.column_findings(pa["df_before"], q["column"])
                st.caption("Part 1 對此欄的發現：" + ("；".join(findings) if findings else "無特別發現"))
            key = f"pa_input_{pa['n']}"
            if q["kind"] in ("multi_index", "multi_names"):
                # 有建議時預設勾選；使用者可以直接按送出，或自行增減
                st.multiselect(q["prompt"], q["labels"], default=q.get("default") or None, key=key)
            elif q["kind"] == "yes_no":
                st.radio(q["prompt"], ["是", "否"], horizontal=True, key=key)
            else:
                st.radio(q["prompt"], q["labels"], key=key)
            st.button("送出此題", type="primary", on_click=_pa_submit)
        if pa is not None and st.button("重新開始清洗"):
            st.session_state.pop("pa", None)
            st.rerun()

elif page.startswith("Part_b"):
    st.title("Part_b 切分與標準化")
    st.markdown("**注意**：分類與迴歸會輸出訓練檔與測試檔；分群會使用全體資料且不切分。"
                "縮放與轉換參數會依本次使用的資料擬合。")
    if need_data():
        st.caption(data_source_text())
        setup = shared_setup_widgets(raw_df, need_task=True, need_id=True, task_options=TASKS)
        no_split = setup.get("task_type") == "clustering"
        if no_split:
            st.info("目前共用任務為分群：資料全數用於分群前處理，不切分訓練集與測試集。")
            split_label, split_method = "不切分", "none"
        else:
            split_label = st.radio("切分比例", list(SPLIT_CHOICES.keys()), horizontal=True)
            split_method = st.radio("切分方式", ["random", "time_ratio", "time_cutoff"],
                                    format_func=lambda v: {"random": "隨機（分層）",
                                                           "time_ratio": "依時間比例（不切斷同一時間點）",
                                                           "time_cutoff": "依時間截止點"}[v],
                                    horizontal=True)
        time_col, cutoff = None, None
        if split_method not in ("random", "none"):
            time_col = st.selectbox("時間欄位", [c for c in raw_df.columns if c != setup["target"]])
            if split_method == "time_cutoff":
                cutoff = st.text_input("截止點（早於此者為訓練，之後為測試）")
        imbalance = "none"
        if setup.get("task_type") == "classification":
            imbalance = st.radio("類別不平衡處理（僅作用於訓練集）", ["none", "over", "under"],
                                 format_func=lambda v: {"none": "不處理", "over": "隨機過採樣",
                                                        "under": "隨機欠採樣"}[v], horizontal=True)

        diag_rows = hints.numeric_table(raw_df, setup["target"], setup["id_cols"], setup["leakage_cols"])
        inv_transform = {v: k for k, v in TRANSFORM_CHOICES.items()}
        method_label = {"none": "不轉換", "log": "取自然對數 ln", "sqrt": "取平方根", "reciprocal": "取倒數 1/x"}
        default_scale = "Z 分數（線性、SVM、K-Means）"
        editor_df = pd.DataFrame({
            "欄位": [r["column"] for r in diag_rows],
            "轉換": [inv_transform[r["suggest_method"]] for r in diag_rows],
            "縮放": [default_scale] * len(diag_rows),
        })
        editor_schema = editor_df["欄位"].tolist()
        previous_editor_schema = st.session_state.get("partb_editor_schema")
        if previous_editor_schema is not None and previous_editor_schema != editor_schema:
            st.session_state["partb_editor_revision"] = int(
                st.session_state.get("partb_editor_revision", 0)
            ) + 1
            st.session_state.pop("partb_editor_base", None)
        st.session_state["partb_editor_schema"] = editor_schema
        saved_editor_df = st.session_state.get("partb_editor_base")
        if (isinstance(saved_editor_df, pd.DataFrame)
                and saved_editor_df.get("欄位", pd.Series(dtype=object)).tolist()
                == editor_df["欄位"].tolist()):
            editor_df = saved_editor_df.copy()
        editor_revision = int(st.session_state.get("partb_editor_revision", 0))
        editor_key = f"partb_editor_{editor_revision}"
        left, right = st.columns([3, 2])
        with right:
            render_hints(hints.partb_hints(raw_df, setup["target"], setup.get("task_type", "classification")),
                         "類別與提醒")
            st.markdown("#### 數值欄位建議")
            st.caption("「轉換」欄已依偏態預填建議值，可在左側改成其他方式；建議僅供參考。")
            if diag_rows:
                st.dataframe(pd.DataFrame([{
                    "欄位": r["column"],
                    "偏態": None if r["info"]["skew"] != r["info"]["skew"] else round(r["info"]["skew"], 2),
                    "建議轉換": method_label[r["suggest_method"]],
                    "說明": r["suggest_text"],
                    "離群值": r["outliers"] or 0,
                    "數量級提醒": r["ratio_hint"],
                } for r in diag_rows]), hide_index=True, use_container_width=True)
        with left:
            scale_rule_col, scale_apply_col = st.columns([3, 2], vertical_alignment="bottom")
            with scale_rule_col:
                scale_to_apply = st.selectbox(
                    "一次套用到所有數值欄位的縮放規則",
                    list(SCALE_CHOICES.keys()), index=list(SCALE_CHOICES.keys()).index(default_scale),
                    key="partb_apply_scale",
                )
            with scale_apply_col:
                apply_scale = st.button(
                    "套用此縮放規則到所有數值欄位", key="partb_apply_scale_button",
                    use_container_width=True,
                )
            st.caption("套用時只會改變縮放欄，各欄位原本的轉換選擇會保留；之後仍可逐欄調整。")
            edited = st.data_editor(
                editor_df, hide_index=True, use_container_width=True,
                column_config={
                    "轉換": st.column_config.SelectboxColumn(options=list(TRANSFORM_CHOICES.keys())),
                    "縮放": st.column_config.SelectboxColumn(options=list(SCALE_CHOICES.keys())),
                }, disabled=["欄位"], key=editor_key)
            if apply_scale:
                updated_editor = edited.copy()
                updated_editor["縮放"] = scale_to_apply
                st.session_state["partb_editor_base"] = updated_editor
                st.session_state["partb_editor_revision"] = editor_revision + 1
                st.rerun()

        action_label = "執行分群前處理（不切分）" if no_split else "執行切分與標準化"
        if st.button(action_label, type="primary"):
            numeric = {row["欄位"]: {"transform": TRANSFORM_CHOICES[row["轉換"]],
                                     "scale": SCALE_CHOICES[row["縮放"]]}
                       for _, row in edited.iterrows()}
            for col in part_b.classify_columns(raw_df, setup["target"])[0]:
                numeric.setdefault(col, {"transform": "none", "scale": "zscore"})
            choices = {
                "target": setup["target"], "task_type": setup.get("task_type", "classification"),
                "split_label": split_label, "split_method": split_method,
                "time_col": time_col, "cutoff": cutoff or None, "imbalance": imbalance,
                "id_cols": setup["id_cols"], "leakage_cols": setup["leakage_cols"],
                "numeric": numeric, "categorical": {},
            }
            with st.spinner("處理中……"):
                try:
                    result = core.run_part_b(raw_df, choices, uploaded.name,
                                             workspace_id=workspace_id)
                    train_df = pd.read_csv(result["train_path"])
                    test_df = (pd.read_csv(result["test_path"])
                               if result.get("test_path")
                               else pd.DataFrame(columns=train_df.columns))
                    st.session_state["partb"] = {
                        "train": train_df,
                        "test": test_df,
                        "choices": choices,
                        "source_fingerprint": dataframe_fingerprint(raw_df),
                        "preprocessing": json.loads(
                            Path(result["params_path"]).read_text(encoding="utf-8")
                        ),
                    }
                    st.session_state["setup"] = dict(setup)
                    if no_split:
                        st.success(f"完成：分群準備資料 {result['n_train']:,} 筆，未切分。")
                    else:
                        st.success(f"完成：訓練 {result['n_train']:,} 筆、測試 {result['n_test']:,} 筆")
                    remember_report("partb", result, "Part_b 報告")
                except Exception as error:
                    st.error(f"執行失敗：{type(error).__name__}: {error}")
        # 換頁回來也能看到最近一次的結果（與其他步驟一致）
        show_remembered("partb")

elif page.startswith("Part 2"):
    st.title("Part 2 ML 準備度檢查")
    st.markdown("**注意**：此步驟為可選。結果僅供參考，最終模型選擇請以 Part 3 為準。")
    if need_data():
        st.caption(data_source_text())
        setup = shared_setup_widgets(raw_df, need_task=True, need_id=True, task_options=TASKS)
        if st.button("執行檢查", type="primary"):
            with st.spinner("檢查中……"):
                result = core.run_part2(raw_df, setup, workspace_id=workspace_id)
            remember_report("part2", result, "Part 2 報告")

        show_remembered("part2")
elif page.startswith("Part 3"):
    st.title("Part 3 模型比較")
    st.markdown("**注意**：建議使用 Part_b 的切分（測試檔），若無則由程式自行切分。"
                "參數請依訓練集的表現調整，不要依測試結果挑選。")
    if need_data():
        st.caption(data_source_text())
        setup = shared_setup_widgets(raw_df, need_task=True, need_id=True, task_options=TASKS)
        task = setup.get("task_type", "classification")
        use_partb = False
        if task != "clustering" and st.session_state.get("partb") is not None:
            use_partb = st.checkbox("使用 Part_b 的訓練／測試檔（推薦）", value=True)
        partb_issues = (partb_mismatches(st.session_state["partb"], raw_df,
                                         setup["target"], task, setup["id_cols"],
                                         setup["leakage_cols"])
                        if use_partb else [])
        if partb_issues:
            st.error("目前設定與 Part_b 輸出不一致（" + "、".join(partb_issues)
                     + "）。請重新執行 Part_b，或取消使用 Part_b 切分。")
        schema = PARAM_SCHEMA_PART3.get(task, {})
        catalog = part_3.MODEL_CATALOG[task]
        options = [n for n in schema if n in catalog]
        if task == "clustering":
            options = list(catalog)
        default_models = {"classification": ["隨機森林（分類）", "邏輯迴歸"],
                          "regression": ["隨機森林（迴歸）", "線性迴歸"],
                          "clustering": ["K-Means", "階層式分群"]}[task]
        selected = st.multiselect("要比較的模型", options,
                                  default=[n for n in default_models if n in options],
                                  key=f"p3_models_{task}")
        unavailable = [n for n in selected if not catalog[n]["available"]()]
        if unavailable:
            st.warning("以下模型未安裝對應套件，執行時會略過：" + "、".join(unavailable))
        overrides = {}
        clustering_params = None
        cluster_setup_error = False
        if task == "clustering":
            st.caption("分群不需要 Target；本次只使用 Silhouette 內部指標，不計算 ARI／NMI。")
            usable_cluster_features = [c for c in raw_df.columns
                                       if c != setup.get("target")
                                       and c not in setup.get("id_cols", [])
                                       and c not in setup.get("leakage_cols", [])]
            if not usable_cluster_features:
                st.warning("分群至少需要一個非 Target、ID 或 Leakage 欄位。")
                cluster_setup_error = True
            cluster_count = st.number_input("K-Means／階層式分群群數", min_value=2,
                                            max_value=max(2, min(50, len(raw_df))),
                                            value=min(3, max(2, len(raw_df))),
                                            step=1, key="p3_cluster_count")
            dbscan_eps = st.number_input("DBSCAN eps", min_value=0.001, value=0.5,
                                         step=0.1, key="p3_dbscan_eps")
            dbscan_min = st.number_input("DBSCAN min_samples", min_value=2, value=5,
                                         step=1, key="p3_dbscan_min_samples")
            clustering_params = {"n_clusters": int(cluster_count), "eps": float(dbscan_eps),
                                 "min_samples": int(dbscan_min)}
        with st.expander("模型參數（可選；預設值通常已足夠）"):
            st.caption("調整後只套用於本次比較。請依訓練集的結果決定，不要依測試結果挑選。")
            for name in selected:
                st.markdown(f"**{name}**")
                params = {spec["name"]: p3_param_input(task, name, spec)
                          for spec in schema.get(name, [])}
                overrides[name] = {"params": params}
        rows3 = len(st.session_state["partb"]["train"]) if use_partb else len(raw_df)
        slow_warning(rows3, selected)
        if job_busy():
            st.caption("目前有任務在背景執行，完成後才能開始新的比較。")
        if st.button("執行模型比較", type="primary",
                     disabled=job_busy() or bool(partb_issues) or cluster_setup_error) and selected:
            if task == "clustering":
                df_train, df_test = raw_df, None
            elif use_partb:
                df_train = st.session_state["partb"]["train"]
                df_test = st.session_state["partb"]["test"]
            else:
                df_train, df_test = raw_df, None
            run_setup = dict(setup, models=selected, split_type="random", time_col=None)
            start_job("part3", "Part 3 報告", core.run_part3, df_train, run_setup,
                      df_test=df_test, overrides=overrides,
                      workspace_id=workspace_id, clustering_params=clustering_params)
        job_panel("part3")
        show_remembered("part3")

elif page.startswith("Part 4"):
    st.title("Part 4 正式訓練")
    st.markdown("**注意**：請使用 Part_b 輸出的訓練檔與測試檔，或上傳同格式的訓練／測試資料。"
                "測試集只用來最後評估，請勿用於挑選模型。")
    use_partb4 = False
    if st.session_state.get("partb") is not None:
        use_partb4 = st.checkbox("使用 Part_b 的訓練／測試檔（推薦）", value=True, key="p4_use_partb")
    if not use_partb4:
        train_file = st.file_uploader("訓練檔（*_train_std）", type=SUPPORTED_DATA_EXTENSIONS, key="p4_train")
        test_file = st.file_uploader("測試檔（*_test_std）", type=SUPPORTED_DATA_EXTENSIONS, key="p4_test")
    if use_partb4:
        st.caption("本頁使用資料：Part_b 產生的訓練檔與測試檔（同一次工作階段）")
        tr = st.session_state["partb"]["train"]
        te = st.session_state["partb"]["test"]
    elif train_file and test_file:
        st.caption(f"本頁使用資料：{train_file.name}（訓練）、{test_file.name}（測試）")
        tr = read_uploaded_data(train_file)
        te = read_uploaded_data(test_file)
    if use_partb4 or (train_file and test_file):
        task_label = st.radio("任務類型", list(SUPERVISED_TASKS.keys()), horizontal=True, key="p4_task")
        task = SUPERVISED_TASKS[task_label]
        target = st.selectbox("Target（Y）欄位", list(tr.columns), key="p4_target")
        partb4_issues = []
        if use_partb4:
            partb4_issues = partb_mismatches(
                st.session_state["partb"], raw_df, target, task,
                st.session_state.get("setup", {}).get("id_cols", []),
                st.session_state.get("setup", {}).get("leakage_cols", []),
            )
            if partb4_issues:
                st.error("目前設定與 Part_b 輸出不一致（" + "、".join(partb4_issues)
                         + "）。請回 Part_b 重新產生切分資料，或改用自行上傳的訓練／測試檔。")
            time_col = st.session_state["partb"]["choices"].get("time_col")
            excluded_features = [time_col] if time_col in tr.columns else []
            if excluded_features:
                st.caption(f"依 Part_b 設定，時間切分欄位「{time_col}」不會作為模型特徵。")
        else:
            excluded_features = st.multiselect(
                "不納入模型的欄位（例如 ID、日期或疑似 Leakage）",
                [c for c in tr.columns if c != target], key="p4_excluded_features",
            )
        feature_pool = [c for c in tr.columns
                        if c != target and c not in excluded_features]
        numeric_features = [c for c in tr.columns
                            if c in feature_pool and pd.api.types.is_numeric_dtype(tr[c])
                            and not pd.api.types.is_bool_dtype(tr[c])]
        categorical_features = [c for c in feature_pool if c not in numeric_features]
        usable_features = numeric_features + categorical_features
        if categorical_features:
            st.info(f"Part 4 會使用 {len(numeric_features)} 個數值欄位與 "
                    f"{len(categorical_features)} 個類別／文字欄位；類別欄位會在訓練 Pipeline 中編碼。")
        if not usable_features:
            st.error("目前沒有可用的特徵欄位，請確認訓練資料除了 Target 外還有可用欄位。")
        if task == "regression":
            options = ["DNN (MLP)", "Decision Tree", "Random Forest", "ExtraTrees", "AdaBoost", "Gradient Boosting"]
        else:
            options = ["Logistic Regression", "Decision Tree (entropy)", "Random Forest", "ExtraTrees",
                       "AdaBoost", "Gradient Boosting (GBDT)", "SVC", "KNN", "Gaussian Naive Bayes", "DNN (MLP)"]
        selected = st.multiselect("要訓練的模型", options, default=options[:2])
        schema4 = PARAM_SCHEMA_REGRESSION if task == "regression" else PARAM_SCHEMA_CLASSIFICATION
        overrides4 = {}
        shown4 = [n for n in selected if n in schema4]
        if shown4:
            with st.expander("模型參數（可選；未修改的參數沿用程式預設）"):
                st.caption("調整後只套用於本次訓練。請依訓練集的結果決定，不要依測試結果挑選。")
                for name in shown4:
                    st.markdown(f"**{name}**")
                    changed = {}
                    for spec in schema4[name]:
                        value = p3_param_input(task, name, spec)
                        if value != spec["default"]:
                            changed[spec["name"]] = value
                    if changed:
                        overrides4[name] = {"params": changed}
        use_grid = st.checkbox("GridSearchCV 調參（交叉驗證最多 5 折，較慢）")
        slow_warning(len(tr), selected)
        confirm4 = True
        if use_grid:
            cv_folds = grid_cv_folds(task, tr[target].dropna())
            if cv_folds < 2:
                if task == "classification":
                    st.error("GridSearchCV 至少需要每個類別有 2 筆訓練資料。請增加資料或取消調參。")
                else:
                    st.error("迴歸 GridSearchCV 至少需要 2 筆訓練資料。請增加資料或取消調參。")
                confirm4 = False
            elif task == "classification" and cv_folds < 5:
                st.info(f"最少類別有 {cv_folds} 筆訓練資料，GridSearchCV 將使用 {cv_folds} 折。")
            elif task == "regression" and cv_folds < 5:
                st.info(f"訓練資料有 {cv_folds} 筆，GridSearchCV 將使用 {cv_folds} 折。")
            fits4 = grid_fit_count(task, selected, cv_folds)
            if fits4 > GRID_CONFIRM_FITS:
                st.warning(f"GridSearchCV 預計要訓練約 {fits4:,} 次模型（每組參數 {cv_folds} 折），可能需要很久。")
                confirm4 = st.checkbox("我了解可能很久，仍要執行", key="p4_confirm")
        if job_busy():
            st.caption("目前有任務在背景執行，完成後才能開始新的訓練。")
        if st.button("開始訓練", type="primary",
                     disabled=job_busy() or not confirm4 or not usable_features
                     or bool(partb4_issues)) and selected:
            start_job("part4", "Part 4 報告", core.run_part4, tr, te, target, task, selected,
                      use_grid=use_grid, overrides=overrides4 or None,
                      preprocessing=(st.session_state["partb"].get("preprocessing")
                                     if use_partb4 else None),
                      user_excluded=excluded_features,
                      workspace_id=workspace_id)
    else:
        st.info("請上傳訓練檔與測試檔。")
    job_panel("part4")
    part4_result = st.session_state.get("results", {}).get("part4", {}).get("result", {})
    part4_output_dir = part4_result.get("output_dir")
    model_dir = Path(part4_output_dir) / "model" if part4_output_dir else None
    if model_dir is not None and model_dir.is_dir():
        model_files = sorted(model_dir.glob("*.joblib"))
        if model_files:
            st.markdown("#### 已訓練模型下載")
            st.caption("模型檔包含已訓練的 Pipeline；可在 Python 使用 core.predict_new_data()，"
                       "或到左側「Part 6 新資料預測」頁上傳資料並產生預測。")
            for model_file in model_files:
                st.download_button(
                    f"下載 {model_file.stem}", model_file.read_bytes(),
                    file_name=model_file.name, mime="application/octet-stream",
                    key=f"download_model_{model_file.resolve()}",
                )
    show_remembered("part4")

elif page.startswith("Part 5"):
    st.title("Part 5 決策樹")
    st.markdown("**注意**：決策樹規則是資料中的關聯，不代表因果；準確率僅供參考。"
                "深度只在訓練集的驗證部分選擇，測試集只做最後評估。")
    if need_data():
        st.caption(data_source_text())
        setup = shared_setup_widgets(raw_df, need_task=True, need_id=True)
        kind5 = "regression" if setup.get("task_type") == "regression" else "classification"
        tree_overrides = {}
        with st.expander("樹的參數（可選；未修改沿用預設。深度由驗證集自動選定，不在此設定）"):
            for spec in PARAM_SCHEMA_PART5[kind5]:
                value = p3_param_input(kind5, "DecisionTree", spec)
                if value != spec["default"]:
                    tree_overrides[spec["name"]] = value
        if job_busy():
            st.caption("目前有任務在背景執行，完成後才能開始新的分析。")
        if st.button("執行決策樹", type="primary", disabled=job_busy()):
            run_setup = dict(setup, time_col=None)
            start_job("part5", "Part 5 報告", core.run_part5, raw_df, run_setup,
                      tree_params=tree_overrides or None,
                      workspace_id=workspace_id)
        job_panel("part5")
        show_remembered("part5")

elif page == MANAGEMENT_PAGE:
    st.title("資料與報告管理")
    st.caption("這裡只管理 outputs 工作區內由程式保存的資料與成果。刪除前會要求再次確認。")
    datasets_tab, reports_tab = st.tabs(["原始與清洗資料", "分析報告與成果"])

    with datasets_tab:
        saved_datasets = discover_saved_datasets()
        data_manage_tab, data_compare_tab = st.tabs(["已保存資料", "兩份資料差異比對"])
        with data_manage_tab:
            st.subheader(f"已保存資料（{len(saved_datasets)}）")
            st.caption("Part_a 清洗完成後會另存清洗後資料；刪除分析報告不會連帶移除這份資料。")
            dataset_query = st.text_input("搜尋資料", key="manager_dataset_search",
                                          placeholder="輸入完整或部分檔名、格式")
            matching_datasets = [item for item in saved_datasets
                                 if dataset_query.casefold() in
                                 f"{item.get('name', '')} {item.get('source_name', '')} "
                                 f"{item['path']}".casefold()]
            if matching_datasets:
                dataset_table = pd.DataFrame([{
                    "類型": item["kind_label"],
                    "檔名": item.get("name", Path(item["path"]).name),
                    "來源檔名": item.get("source_name", ""),
                    "格式": Path(item["path"]).suffix.lower(),
                    "大小": format_bytes(item["size_bytes"]),
                    "保存時間": item.get("saved_at", ""),
                    "工作區": str(Path(item["path"]).parent.relative_to(OUTPUTS_ROOT)),
                } for item in matching_datasets])
                st.dataframe(dataset_table, use_container_width=True, hide_index=True)
                dataset_options = {item["path"]: item for item in matching_datasets}
                if st.session_state.get("manager_dataset_choice") not in dataset_options:
                    st.session_state.pop("manager_dataset_choice", None)
                selected_source = st.selectbox(
                    "選擇要管理的資料", list(dataset_options),
                    format_func=lambda path: (
                        f"{dataset_options[path]['kind_label']}｜"
                        f"{dataset_options[path].get('name', Path(path).name)} · "
                        f"{format_bytes(dataset_options[path]['size_bytes'])} · "
                        f"{saved_dataset_time(dataset_options[path])}"
                    ),
                    key="manager_dataset_choice",
                )
                record = dataset_options[selected_source]
                st.code(str(Path(record["path"]).relative_to(OUTPUTS_ROOT)), language=None)
                if record["kind"] == "original":
                    st.caption("刪除只會移除保存的原始檔與來源索引；既有分析報告會保留。")
                    delete_label = "刪除選取的原始資料"
                    confirm_label = "原始資料"
                else:
                    st.caption("清洗後資料獨立保存；刪除不會移除原始資料或清洗報告。")
                    delete_label = "刪除選取的清洗後資料"
                    confirm_label = "清洗後資料"
                source_confirm_key = "confirm_delete_source_" + hashlib.sha1(
                    selected_source.encode("utf-8")
                ).hexdigest()[:10]
                source_confirmed = st.checkbox(
                    f"確認刪除{confirm_label}「{record.get('name', Path(selected_source).name)}」",
                    key=source_confirm_key,
                )
                if st.button(delete_label, disabled=not source_confirmed,
                             key="delete_managed_source", type="secondary"):
                    try:
                        if record["kind"] == "original":
                            st.session_state.setdefault("_deleted_source_fingerprints", set()).add(
                                record.get("fingerprint")
                            )
                        delete_saved_dataset(record)
                        st.session_state.setdefault(
                            "_pending_management_widget_clear", []
                        ).append(source_confirm_key)
                        st.success(f"{confirm_label}已刪除；其他資料與成果保留。")
                        st.rerun()
                    except (OSError, ValueError) as error:
                        st.error(f"刪除失敗：{error}")
            else:
                st.info("沒有符合搜尋條件的已保存資料。")

        with data_compare_tab:
            st.subheader("兩份資料差異比對")
            if len(saved_datasets) < 2:
                st.info("至少保存兩份資料後，才能進行比對。清洗後資料會自動出現在這裡。")
            else:
                compare_options = {item["path"]: item for item in saved_datasets}
                compare_paths = list(compare_options)
                for key in ("manager_compare_left", "manager_compare_right"):
                    if st.session_state.get(key) not in compare_options:
                        st.session_state.pop(key, None)
                compare_label = lambda path: (
                    f"{compare_options[path]['kind_label']}｜"
                    f"{compare_options[path].get('name', Path(path).name)} · "
                    f"{format_bytes(compare_options[path]['size_bytes'])} · "
                    f"{saved_dataset_time(compare_options[path])}"
                )
                left_col, right_col = st.columns(2)
                with left_col:
                    left_path = st.selectbox("資料 A", compare_paths,
                                             format_func=compare_label,
                                             key="manager_compare_left")
                with right_col:
                    default_right = min(1, len(compare_paths) - 1)
                    right_path = st.selectbox("資料 B", compare_paths,
                                              index=default_right,
                                              format_func=compare_label,
                                              key="manager_compare_right")
                if left_path == right_path:
                    st.warning("請選擇兩份不同的資料。")
                else:
                    left_record, right_record = compare_options[left_path], compare_options[right_path]
                    try:
                        left_df = read_saved_dataset_cached(
                            left_path, left_record["modified"], left_record["size_bytes"])
                        right_df = read_saved_dataset_cached(
                            right_path, right_record["modified"], right_record["size_bytes"])
                        common_columns = [column for column in left_df.columns
                                          if column in set(right_df.columns)]
                        likely_keys = []
                        for column in common_columns:
                            normalized = str(column).strip().casefold()
                            looks_like_key = (normalized in {"id", "record_id", "row_id", "key"}
                                              or normalized.endswith(("_id", " id")))
                            if (looks_like_key and left_df[column].notna().all()
                                    and right_df[column].notna().all()
                                    and left_df[column].is_unique and right_df[column].is_unique):
                                likely_keys.append(column)
                        if "manager_compare_keys" in st.session_state:
                            st.session_state["manager_compare_keys"] = [
                                column for column in st.session_state["manager_compare_keys"]
                                if column in common_columns
                            ]
                        key_columns = st.multiselect(
                            "比對鍵欄位（可複選；留空時以整列內容比對並忽略列順序）",
                            common_columns, default=likely_keys[:1],
                            key="manager_compare_keys",
                        )
                        if st.button("開始比對", type="primary", key="run_dataset_comparison"):
                            if len(left_df.columns) != len(set(left_df.columns)) or \
                                    len(right_df.columns) != len(set(right_df.columns)):
                                st.error("資料含重複欄名，請先整理欄名後再比較。")
                            else:
                                comparison = compare_saved_dataframes(
                                    left_df, right_df, key_columns)
                                if comparison.get("error"):
                                    st.error(comparison["error"])
                                else:
                                    st.caption(f"比對方式：{comparison['method']}")
                                    st.write({
                                        "資料 A 列數": len(left_df), "資料 B 列數": len(right_df),
                                        "資料 A 欄數": len(left_df.columns),
                                        "資料 B 欄數": len(right_df.columns),
                                        "A 有、B 沒有的資料列": comparison["left_only_count"],
                                        "B 有、A 沒有的資料列": comparison["right_only_count"],
                                        "值不同的儲存格": len(comparison["changed_cells"]),
                                    })
                                    schema = comparison["schema"]
                                    schema_col_a, schema_col_b = st.columns(2)
                                    with schema_col_a:
                                        st.write("**A 獨有欄位**", schema["左側獨有欄位"] or "無")
                                        st.write("**B 獨有欄位**", schema["右側獨有欄位"] or "無")
                                    with schema_col_b:
                                        st.write("**共同欄位數**", len(schema["共同欄位"]))
                                        if schema["欄位型別不同"]:
                                            st.write("**型別不同的欄位**")
                                            st.dataframe(pd.DataFrame(schema["欄位型別不同"]),
                                                         use_container_width=True, hide_index=True)
                                    if not key_columns:
                                        st.info("未選比對鍵時，整列比對會忽略列順序；任何欄位值變更會呈現為一列移除及一列新增。")
                                    for title, frame in (
                                        ("值不同的欄位與儲存格", comparison["changed_cells"]),
                                        ("只出現在資料 A 的鍵值", comparison["removed_rows"]),
                                        ("只出現在資料 B 的鍵值", comparison["added_rows"]),
                                    ):
                                        if not frame.empty:
                                            with st.expander(f"{title}（{len(frame):,}）"):
                                                st.dataframe(frame.head(500), use_container_width=True,
                                                             hide_index=True)
                                                if len(frame) > 500:
                                                    st.caption("畫面最多顯示前 500 筆。")
                    except (OSError, ValueError, TypeError, pd.errors.ParserError) as error:
                        st.error(f"讀取資料或比對失敗：{error}")

    with reports_tab:
        reports_for_management = discover_saved_reports()
        st.subheader(f"已保存報告（{len(reports_for_management)}）")
        report_query = st.text_input("搜尋報告", key="manager_report_search",
                                     placeholder="輸入檔名、資料集、步驟或日期")
        matching_reports = [item for item in reports_for_management
                            if report_query.casefold() in
                            f"{item['relative']} {item['path']}".casefold()]
        if matching_reports:
            report_table = pd.DataFrame([{
                "報告檔名": Path(item["path"]).name,
                "資料夾／步驟": str(Path(item["relative"]).parent),
                "修改時間": datetime.fromtimestamp(item["modified"]).strftime("%Y-%m-%d %H:%M"),
                "報告大小": format_bytes(item["size_bytes"]),
                "該次成果大小": format_bytes(folder_size_bytes(Path(item["path"]).parent)),
            } for item in matching_reports])
            st.dataframe(report_table, use_container_width=True, hide_index=True)
            report_options = {item["path"]: item for item in matching_reports}
            if st.session_state.get("manager_report_choice") not in report_options:
                st.session_state.pop("manager_report_choice", None)
            selected_managed_report = st.selectbox(
                "選擇要檢視或整理的報告", list(report_options),
                format_func=lambda path: sidebar_report_labels.get(
                    path, report_options[path]["relative"]),
                key="manager_report_choice",
            )
            report_record = report_options[selected_managed_report]
            report_path = Path(selected_managed_report)
            report_folder = report_path.parent
            st.caption(f"完整路徑：{report_record['relative']}")
            report_text = report_path.read_text(encoding="utf-8", errors="replace")
            st.download_button(
                "下載選取的報告", report_path.read_bytes(), file_name=report_path.name,
                mime="text/plain", key=f"manager_download_{report_path.resolve()}",
            )
            with st.expander("預覽報告"):
                st.markdown(to_md(report_text))
            st.warning(
                f"刪除會移除整個成果資料夾「{report_folder.relative_to(OUTPUTS_ROOT)}」，"
                "包括此報告、圖表、表格和模型檔。原始資料不會刪除。"
            )
            report_confirm_key = "confirm_delete_report_" + hashlib.sha1(
                selected_managed_report.encode("utf-8")
            ).hexdigest()[:10]
            report_confirmed = st.checkbox(
                "我確認刪除這份報告所在的整個成果資料夾。", key=report_confirm_key,
            )
            if st.button("刪除選取報告及該次成果", disabled=not report_confirmed,
                         key="delete_managed_report", type="secondary"):
                try:
                    deleted_folder = delete_report_output(selected_managed_report)
                    forget_deleted_output(deleted_folder)
                    st.session_state.setdefault(
                        "_pending_management_widget_clear", []
                    ).append(report_confirm_key)
                    st.success("該次報告與成果資料夾已刪除。")
                    st.rerun()
                except (OSError, ValueError) as error:
                    st.error(f"刪除失敗：{error}")
        else:
            st.info("沒有符合搜尋條件的已保存報告。")

elif page == HISTORY_PAGE:
    st.title("歷史報告庫")
    st.caption(f"共找到 {len(history_reports)} 份報告；檔案保存在專案的 outputs 資料夾。")
    selected_report = st.session_state.get("history_report_to_view")
    if not selected_report:
        st.info("請從左側「歷史報告庫」選擇報告，再按「開啟所選報告」。")
    else:
        report_path = Path(selected_report)
        if not report_path.is_file():
            st.error("找不到這份報告檔案；它可能已被移動或刪除。請重新整理左側報告清單。")
        else:
            relative_path = report_path.relative_to(OUTPUTS_ROOT)
            st.caption(f"報告來源：{relative_path}")
            report_text = report_path.read_text(encoding="utf-8", errors="replace")
            st.download_button(
                "下載此報告", report_path.read_bytes(),
                file_name=report_path.name, mime="text/plain",
                key=f"download_history_{report_path.resolve()}",
            )
            st.markdown(to_md(report_text))

elif page == "Part 6 新資料預測":
    st.title("Part 6 新資料預測")
    st.markdown("選擇 Part 4 已訓練並保存的模型，再上傳新資料產生預測。"
                "預測資料需包含模型訓練時使用的欄位；未知類別會依模型前處理規則處理。")
    saved_models = discover_saved_models()
    if not saved_models:
        st.info("目前在 outputs 資料夾找不到模型。請先在 Part 4 訓練並保存模型。")
    else:
        model_paths = [item["path"] for item in saved_models]
        model_labels = {item["path"]: item["label"] for item in saved_models}
        if st.session_state.get("prediction_model_path") not in set(model_paths):
            st.session_state.pop("prediction_model_path", None)
        selected_model = st.selectbox(
            "已保存模型", model_paths,
            format_func=lambda path: model_labels[path], key="prediction_model_path",
        )
        prediction_file = st.file_uploader(
            "新資料檔", type=SUPPORTED_DATA_EXTENSIONS, key="prediction_new_data",
        )
        prediction_df = None
        if prediction_file is not None:
            try:
                prediction_df = read_uploaded_data(prediction_file)
                st.caption(f"資料列數 {len(prediction_df):,}；欄數 {prediction_df.shape[1]:,}")
                st.dataframe(prediction_df.head(10), use_container_width=True)
            except Exception as error:
                st.error(f"新資料讀取失敗：{type(error).__name__}: {error}")

        if st.button("產生預測", type="primary", disabled=prediction_df is None):
            try:
                artifact = joblib.load(selected_model)
                predicted = core.predict_new_data(artifact, prediction_df)
                prediction_result = prediction_df.copy()
                prediction_column = "預測值"
                suffix = 2
                while prediction_column in prediction_result.columns:
                    prediction_column = f"預測值_{suffix}"
                    suffix += 1
                prediction_result[prediction_column] = predicted.iloc[:, 0].to_numpy()

                data_fingerprint = hashlib.sha256(prediction_file.getvalue()).hexdigest()[:12]
                prediction_workspace = f"{Path(prediction_file.name).stem}_{data_fingerprint}"
                output_path = core.new_persistent_output_dir("prediction", prediction_workspace)
                csv_path = output_path / "predictions.csv"
                prediction_result.to_csv(csv_path, index=False, encoding="utf-8-sig")
                target = artifact.get("target", "未記錄") if isinstance(artifact, dict) else "未記錄"
                report_text = (
                    "Part 6 新資料預測報告\n"
                    f"模型檔：{selected_model}\n"
                    f"Target：{target}\n"
                    f"新資料：{prediction_file.name}\n"
                    f"預測筆數：{len(prediction_result):,}\n"
                    f"預測欄位：{prediction_column}\n"
                    f"預測結果：{csv_path.name}\n"
                )
                (output_path / "report.txt").write_text(report_text, encoding="utf-8")
                st.session_state["prediction_result"] = {
                    "report_text": report_text,
                    "output_dir": str(output_path),
                    "csv_path": str(csv_path),
                    "model_path": selected_model,
                    "data_fingerprint": data_fingerprint,
                }
            except Exception as error:
                st.error(f"預測失敗：{type(error).__name__}: {error}")

        prediction_saved = st.session_state.get("prediction_result")
        current_data_fingerprint = (hashlib.sha256(prediction_file.getvalue()).hexdigest()[:12]
                                    if prediction_file is not None else None)
        if (prediction_saved
                and (prediction_saved.get("model_path") != selected_model
                     or prediction_saved.get("data_fingerprint") != current_data_fingerprint)):
            prediction_saved = None
        if prediction_saved:
            st.dataframe(pd.read_csv(prediction_saved["csv_path"]), use_container_width=True)
            st.download_button(
                "下載預測結果（CSV）", Path(prediction_saved["csv_path"]).read_bytes(),
                file_name="predictions.csv", mime="text/csv",
                key=f"download_predictions_{prediction_saved['csv_path']}",
            )
            show_report(prediction_saved, "本次預測報告")

with st.sidebar:
    st.divider()
    manual_button("manual_side")
_persist_workspace(workspace_id)
