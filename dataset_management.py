"""已保存資料管理、清洗結果保存與兩份資料差異比對。"""

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from common import safe_path_component


OUTPUTS_ROOT = Path(__file__).resolve().parent / "outputs"
SUPPORTED_DATA_EXTENSIONS = {"csv", "xlsx", "xls", "json", "parquet"}


def format_bytes(size):
    size = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024


def saved_dataset_time(record):
    try:
        return datetime.fromisoformat(str(record.get("saved_at"))).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return datetime.fromtimestamp(record["modified"]).strftime("%Y-%m-%d %H:%M")


def discover_saved_datasets():
    records = []
    if not OUTPUTS_ROOT.is_dir():
        return records
    web_root = OUTPUTS_ROOT / "web"
    for manifest in web_root.glob("*/source.json"):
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
    for manifest in web_root.glob("*/cleaned_datasets/*/dataset.json"):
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
    for path in web_root.glob("*/part_a_*/cleaned_data.csv"):
        try:
            path = path.resolve()
            path.relative_to(OUTPUTS_ROOT.resolve())
            if not path.is_file() or not path.parent.name.startswith("part_a_"):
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


def persist_cleaned_dataset(df, source_name, workspace_id, run_id):
    """另存清洗結果，讓它不依附清洗報告資料夾的生命週期。"""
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


def _safe_output_child(path):
    root = OUTPUTS_ROOT.resolve()
    candidate = Path(path).resolve()
    try:
        relative = candidate.relative_to(root)
    except ValueError:
        return None
    return candidate if relative.parts else None


def delete_saved_dataset(record):
    """刪除原始資料或清洗資料，不移除其他分析成果。"""
    source = _safe_output_child(record.get("path", ""))
    if record.get("kind") == "original":
        manifest = _safe_output_child(record.get("manifest", ""))
        if (source is None or manifest is None or manifest.name != "source.json"
                or source.parent != manifest.parent or not source.is_file()):
            raise ValueError("原始資料路徑不符合安全刪除條件。")
        source.unlink()
        manifest.unlink(missing_ok=True)
        return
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
    manifest = _safe_output_child(record.get("manifest", ""))
    if (source is None or manifest is None or manifest.name != "dataset.json"
            or source.parent != manifest.parent or source.name != record.get("name")
            or "cleaned_datasets" not in source.parts or not source.is_file()):
        raise ValueError("清洗資料路徑不符合安全刪除條件。")
    mark_cleaned_dataset_deleted(manifest.parent.parent.parent, manifest.parent.name)
    source.unlink()
    manifest.unlink(missing_ok=True)
    (source.parent / "cleaning_history.json").unlink(missing_ok=True)
    try:
        source.parent.rmdir()
    except OSError:
        pass


def _read_saved_table(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        last_error = None
        for encoding in ("utf-8-sig", "utf-8", "cp950", "big5"):
            try:
                return pd.read_csv(path, encoding=encoding)
            except UnicodeDecodeError as error:
                last_error = error
        raise ValueError(f"無法讀取保存的 CSV：{path.name}") from last_error
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError("不支援此資料格式。")


@st.cache_data(show_spinner=False, max_entries=8)
def read_saved_dataset_cached(path, modified, size_bytes):
    """依檔案時間與大小快取管理頁面讀取的資料集。"""
    return _read_saved_table(path)


def compare_saved_dataframes(left, right, key_columns):
    """比較欄位結構、鍵值列及共同欄位的儲存格差異。"""
    left_columns = list(left.columns)
    right_columns = list(right.columns)
    right_set = set(right_columns)
    left_set = set(left_columns)
    common_columns = [column for column in left_columns if column in right_set]
    schema = {
        "左側獨有欄位": [column for column in left_columns if column not in right_set],
        "右側獨有欄位": [column for column in right_columns if column not in left_set],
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
                "left_only_count": len(removed_indices), "right_only_count": len(added_indices),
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
    changed_cell_count = 0
    max_change_details = 5000
    for column in (column for column in common_columns if column not in key_columns):
        left_values = both[f"{column}__左側"].astype("object")
        right_values = both[f"{column}__右側"].astype("object")
        equal = left_values.eq(right_values).fillna(False) | (
            left_values.isna() & right_values.isna())
        changed_indices = both.index[~equal]
        changed_cell_count += len(changed_indices)
        remaining = max_change_details - len(changes)
        for row_index in changed_indices[:max(remaining, 0)]:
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
        "changed_cell_count": changed_cell_count,
        "changed_cells": pd.DataFrame(changes),
        "removed_rows": unmatched_records(left_only, left_columns, "左側"),
        "added_rows": unmatched_records(right_only, right_columns, "右側"),
    }


def _cleaning_output_dir(record):
    if record.get("kind") == "cleaned_legacy":
        return Path(record["path"]).parent
    if record.get("kind") == "cleaned":
        manifest = Path(record.get("manifest", ""))
        workspace_dir = manifest.parent.parent.parent
        return workspace_dir / manifest.parent.name
    return None


LEGACY_FOOTER_RE = re.compile(r"列數：([\d,]+)\s*→\s*([\d,]+)；欄數：(\d+)\s*→\s*(\d+)")


def _to_int(text):
    try:
        return int(str(text).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def parse_legacy_cleaning_log(text):
    """把舊版 cleaning_log.txt 解析成與 cleaning_history.json 相近的結構。

    解析不到任何步驟也找不到列數欄數時回傳 None，呼叫端應改顯示原文。
    """
    actions, type_rows = [], []
    section = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("【"):
            if "清理紀錄" in stripped:
                section = "actions"
            elif "前後摘要" in stripped:
                section = "types"
            else:
                section = None
            continue
        if section is None or not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if all(cell and set(cell) <= set(":-") for cell in cells):
            continue  # Markdown 表格的分隔列
        if section == "actions" and len(cells) == 7 and cells[0] != "#":
            actions.append({
                "step": cells[1],
                "column": None if cells[2] in ("", "-") else cells[2],
                "detail": cells[3],
                "rows_affected": _to_int(cells[4]) or 0,
                "before": cells[5],
                "after": cells[6],
            })
        elif section == "types" and len(cells) == 6 and cells[0] != "欄位":
            type_rows.append({
                "欄位": cells[0], "清理前型態": cells[1], "清理後型態": cells[2],
                "清理前缺失": cells[3], "清理後缺失": cells[4], "狀態": cells[5],
            })
    footer = LEGACY_FOOTER_RE.search(text)
    if not actions and not footer:
        return None
    history = {"actions": actions, "legacy_types": type_rows}
    if footer:
        history.update(
            before_rows=_to_int(footer.group(1)), after_rows=_to_int(footer.group(2)),
            before_columns=_to_int(footer.group(3)), after_columns=_to_int(footer.group(4)),
        )
    return history


def _load_cleaning_history(record):
    """回傳 (history, 原始報告文字)。新版優先讀 JSON；舊版讀 cleaning_log.txt 並嘗試解析。"""
    output_dir = _cleaning_output_dir(record)
    saved_copy = (Path(record["path"]).parent / "cleaning_history.json"
                  if record.get("kind") == "cleaned" else None)
    history_path = (saved_copy if saved_copy and saved_copy.is_file()
                    else output_dir / "cleaning_history.json" if output_dir else None)
    if history_path and history_path.is_file():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
            if history:
                return history, None
        except (OSError, ValueError, TypeError):
            pass
    legacy_log_path = output_dir / "cleaning_log.txt" if output_dir else None
    if legacy_log_path and legacy_log_path.is_file():
        text = legacy_log_path.read_text(encoding="utf-8", errors="replace")
        return parse_legacy_cleaning_log(text), text
    return None, None


def _render_history_details(history, record_index):
    metric_cols = st.columns(4)
    before_rows, after_rows = history.get("before_rows"), history.get("after_rows")
    before_cols, after_cols = history.get("before_columns"), history.get("after_columns")
    actions = history.get("actions") or []
    affected = sum(int(item.get("rows_affected", 0) or 0) for item in actions)
    metric_cols[0].metric("資料列", f"{_fmt_count(before_rows)} → {_fmt_count(after_rows)}")
    metric_cols[1].metric("欄位", f"{_fmt_count(before_cols)} → {_fmt_count(after_cols)}")
    metric_cols[2].metric("清洗動作", len(actions))
    metric_cols[3].metric("各步驟影響筆數合計", f"{affected:,}")

    if actions:
        st.dataframe(pd.DataFrame([{
            "欄位": item.get("column") or "全資料",
            "清洗動作": item.get("detail", item.get("step", "")),
            "影響筆數": int(item.get("rows_affected", 0) or 0),
        } for item in actions]), use_container_width=True, hide_index=True)
        examples = [item for item in actions
                    if item.get("before", "-") != "-" or item.get("after", "-") != "-"]
        if examples:
            with st.expander("查看清洗前後範例"):
                st.dataframe(pd.DataFrame([{
                    "欄位": item.get("column") or "全資料",
                    "清洗動作": item.get("detail", item.get("step", "")),
                    "清洗前範例": item.get("before", "-"),
                    "清洗後範例": item.get("after", "-"),
                } for item in examples]), use_container_width=True, hide_index=True)
    else:
        st.info("此流程沒有套用清洗動作。")

    if history.get("legacy_types"):
        with st.expander("查看清理前後型態與缺失摘要"):
            st.dataframe(pd.DataFrame(history["legacy_types"]),
                         use_container_width=True, hide_index=True)


def _fmt_count(value):
    return f"{int(value):,}" if value is not None else "?"


def render_cleaning_history(records):
    """在資料比較頁下方全寬呈現所選資料的清洗履歷；每筆資料一個可收合區塊。"""
    st.subheader("清洗履歷")
    cleaned_records = [record for record in records
                       if record.get("kind") in {"cleaned", "cleaned_legacy"}]
    if not cleaned_records:
        st.info("所選資料沒有 Part_a 清洗履歷。")
        return
    for index, record in enumerate(cleaned_records):
        history, legacy_text = _load_cleaning_history(record)
        name = record.get("name", Path(record["path"]).name)
        if history and history.get("before_rows") is not None:
            summary = (f"資料列 {_fmt_count(history.get('before_rows'))}→"
                       f"{_fmt_count(history.get('after_rows'))}")
        else:
            summary = "資料列資訊未記錄"
        action_count = len(history.get("actions") or []) if history else 0
        with st.expander(f"{name}｜{summary}｜清洗動作 {action_count} 項"):
            st.caption(f"來源：{record.get('source_name') or '來源檔名未記錄'}")
            if history:
                if record.get("kind") == "cleaned_legacy" or history.get("legacy_types"):
                    st.caption("舊版清洗紀錄，已由原始報告解析；解析不完整時請看下方原文。")
                _render_history_details(history, index)
            elif legacy_text is None:
                st.info("找不到這份資料對應的清洗紀錄檔。")
            else:
                st.info("無法解析為結構化表格，以下顯示原始報告文字。")
            if legacy_text is not None:
                st.download_button(
                    "下載清洗報告（原文 .txt）", data=legacy_text.encode("utf-8"),
                    file_name=f"{Path(record['path']).stem}_cleaning_log.txt",
                    mime="text/plain", key=f"clean_dl_{index}_{name}")
                with st.expander("查看原始報告文字"):
                    st.code(legacy_text, language=None, wrap_lines=True)


def render_saved_dataset_manager():
    saved_datasets = discover_saved_datasets()
    data_manage_tab, data_compare_tab = st.tabs(["已保存資料", "兩份資料差異比對"])

    with data_manage_tab:
        st.subheader(f"已保存資料（{len(saved_datasets)}）")
        st.caption("Part_a 清洗完成後會另存清洗後資料；刪除分析報告不會連帶移除它。")
        dataset_query = st.text_input("搜尋資料", key="manager_dataset_search",
                                      placeholder="輸入完整或部分檔名、格式")
        matching_datasets = [item for item in saved_datasets
                             if dataset_query.casefold() in
                             f"{item.get('name', '')} {item.get('source_name', '')} "
                             f"{item['path']}".casefold()]
        if not matching_datasets:
            st.info("沒有符合搜尋條件的已保存資料。")
        else:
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
            options = {item["path"]: item for item in matching_datasets}
            if st.session_state.get("manager_dataset_choice") not in options:
                st.session_state.pop("manager_dataset_choice", None)
            selected_path = st.selectbox(
                "選擇要管理的資料", list(options),
                format_func=lambda path: (
                    f"{options[path]['kind_label']}｜{options[path].get('name', Path(path).name)} · "
                    f"{format_bytes(options[path]['size_bytes'])} · "
                    f"{saved_dataset_time(options[path])}"
                ), key="manager_dataset_choice",
            )
            record = options[selected_path]
            st.code(str(Path(record["path"]).relative_to(OUTPUTS_ROOT)), language=None)
            if record["kind"] == "original":
                st.caption("刪除只會移除保存的原始檔與來源索引；既有分析報告會保留。")
                delete_label, confirm_label = "刪除選取的原始資料", "原始資料"
            else:
                st.caption("清洗後資料獨立保存；刪除不會移除原始資料或清洗報告。")
                delete_label, confirm_label = "刪除選取的清洗後資料", "清洗後資料"
            confirm_key = "confirm_delete_source_" + hashlib.sha1(
                selected_path.encode("utf-8")).hexdigest()[:10]
            confirmed = st.checkbox(
                f"確認刪除{confirm_label}「{record.get('name', Path(selected_path).name)}」",
                key=confirm_key,
            )
            if st.button(delete_label, disabled=not confirmed,
                         key="delete_managed_source", type="secondary"):
                try:
                    if record["kind"] == "original":
                        st.session_state.setdefault("_deleted_source_fingerprints", set()).add(
                            record.get("fingerprint"))
                    delete_saved_dataset(record)
                    st.session_state.setdefault("_pending_management_widget_clear", []).append(
                        confirm_key)
                    st.success(f"{confirm_label}已刪除；其他資料與成果保留。")
                    st.rerun()
                except (OSError, ValueError) as error:
                    st.error(f"刪除失敗：{error}")

    with data_compare_tab:
        st.subheader("兩份資料差異比對")
        if len(saved_datasets) < 2:
            st.info("至少保存兩份資料後，才能進行比對。清洗後資料會自動出現在這裡。")
            return
        options = {item["path"]: item for item in saved_datasets}
        paths = list(options)
        for key in ("manager_compare_left", "manager_compare_right"):
            if st.session_state.get(key) not in options:
                st.session_state.pop(key, None)
        label = lambda path: (
            f"{options[path]['kind_label']}｜{options[path].get('name', Path(path).name)} · "
            f"{format_bytes(options[path]['size_bytes'])} · {saved_dataset_time(options[path])}"
        )
        left_col, right_col = st.columns(2)
        with left_col:
            left_path = st.selectbox("資料 A", paths, format_func=label,
                                     key="manager_compare_left")
        with right_col:
            right_path = st.selectbox("資料 B", paths, index=min(1, len(paths) - 1),
                                      format_func=label, key="manager_compare_right")
        if left_path == right_path:
            st.warning("請選擇兩份不同的資料。")
            return
        left_record, right_record = options[left_path], options[right_path]
        try:
            left = read_saved_dataset_cached(left_path, left_record["modified"],
                                             left_record["size_bytes"])
            right = read_saved_dataset_cached(right_path, right_record["modified"],
                                              right_record["size_bytes"])
            if (len(left.columns) != len(set(left.columns))
                    or len(right.columns) != len(set(right.columns))):
                st.error("資料含重複欄名，請先整理欄名後再比較。")
                return
            common_columns = [column for column in left.columns if column in set(right.columns)]
            likely_keys = []
            for column in common_columns:
                normalized = str(column).strip().casefold()
                is_id = (normalized in {"id", "record_id", "row_id", "key"}
                         or normalized.endswith(("_id", " id")))
                if (is_id and left[column].notna().all() and right[column].notna().all()
                        and left[column].is_unique and right[column].is_unique):
                    likely_keys.append(column)
            if "manager_compare_keys" in st.session_state:
                st.session_state["manager_compare_keys"] = [
                    column for column in st.session_state["manager_compare_keys"]
                    if column in common_columns]
            with st.form("dataset_comparison_form"):
                key_columns = st.multiselect(
                    "比對鍵欄位（可複選；留空時以整列內容比對並忽略列順序）",
                    common_columns, default=likely_keys[:1], key="manager_compare_keys")
                submitted = st.form_submit_button("開始比對", type="primary")
            if not submitted:
                return
            with st.spinner("正在比對資料，請稍候…"):
                result = compare_saved_dataframes(left, right, key_columns)
            if result.get("error"):
                st.error(result["error"])
                return
            results_col = st.container()
            with results_col:
                st.caption(f"比對方式：{result['method']}")
                st.write({
                    "資料 A 列數": len(left), "資料 B 列數": len(right),
                    "資料 A 欄數": len(left.columns), "資料 B 欄數": len(right.columns),
                    "A 有、B 沒有的資料列": result["left_only_count"],
                    "B 有、A 沒有的資料列": result["right_only_count"],
                    "值不同的儲存格": result.get("changed_cell_count",
                                                len(result["changed_cells"])),
                })
                schema = result["schema"]
                schema_a, schema_b = st.columns(2)
                with schema_a:
                    st.write("**A 獨有欄位**", schema["左側獨有欄位"] or "無")
                    st.write("**B 獨有欄位**", schema["右側獨有欄位"] or "無")
                with schema_b:
                    st.write("**共同欄位數**", len(schema["共同欄位"]))
                    if schema["欄位型別不同"]:
                        st.write("**型別不同的欄位**")
                        st.dataframe(pd.DataFrame(schema["欄位型別不同"]),
                                     use_container_width=True, hide_index=True)
                if not key_columns:
                    st.info("未選比對鍵時，整列比對會忽略列順序；值變更會呈現為一列移除及一列新增。")
                for title, frame in (
                    ("值不同的欄位與儲存格", result["changed_cells"]),
                    ("只出現在資料 A 的資料列", result["removed_rows"]),
                    ("只出現在資料 B 的資料列", result["added_rows"]),
                ):
                    if not frame.empty:
                        with st.expander(f"{title}（{len(frame):,}）"):
                            st.dataframe(frame.head(500), use_container_width=True, hide_index=True)
                            detail_total = (result.get("changed_cell_count", len(frame))
                                            if title == "值不同的欄位與儲存格" else len(frame))
                            if detail_total > 500:
                                st.caption(f"畫面最多顯示前 500 筆；完整差異共 {detail_total:,} 筆。")
                            elif (title == "值不同的欄位與儲存格"
                                  and detail_total > len(frame)):
                                st.caption(f"完整差異共 {detail_total:,} 筆；僅保留前 {len(frame):,} 筆明細。")
            render_cleaning_history([left_record, right_record])
        except (OSError, ValueError, TypeError, pd.errors.ParserError) as error:
            st.error(f"讀取資料或比對失敗：{error}")
