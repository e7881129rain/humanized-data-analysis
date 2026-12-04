"""
核心邏輯（不含任何介面程式）。Streamlit 介面（app.py）只呼叫這裡的函式，
因此這些函式可以在沒有介面的情況下測試。需與 common.py 及各 part_*.py 放同一資料夾。
"""

import progress
import threading
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

import part_1


from common import start_table_sink, note_title, finish_table_sink


class MemoryReport:
    """與 ReportWriter 介面相同，但把內容存在記憶體（給 Streamlit 顯示用）。
    若給 output_dir，表格會另存 CSV 到 output_dir/tables/。"""

    def __init__(self, output_dir=None):
        self.lines = []
        self.output_dir = output_dir
        self._finished = False
        start_table_sink()

    def write(self, message=""):
        note_title(message)
        self.lines.append(str(message))

    def finish(self):
        if not self._finished:
            if self.output_dir is not None:
                self.output_dir = Path(self.output_dir)
                self.output_dir.mkdir(parents=True, exist_ok=True)
                (self.output_dir / "report.txt").write_text(
                    self.text_body(), encoding="utf-8")
            finish_table_sink(self.output_dir)
            self._finished = True

    def close(self):
        self.finish()

    def text(self):
        self.finish()
        return self.text_body()

    def text_body(self):
        return "\n".join(self.lines)


def run_part1(df, source_name, output_dir=None, workspace_id=None):
    """
    執行 Part 1 資料品質診斷。
    回傳 dict：report_text（報告全文）、heatmap_path（熱圖路徑或 None）、
    output_dir（輸出資料夾）。
    output_dir 為 None 時建立永久網頁輸出資料夾。
    """
    if output_dir is None:
        output_dir = _new_dir("part1", workspace_id)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report = MemoryReport(output_dir)
    part_1.run_data_quality_check(df, report, source_name, output_dir=output_dir)

    heatmap = output_dir / "correlation_heatmap.png"
    return {
        "report_text": report.text(),
        "heatmap_path": str(heatmap) if heatmap.exists() else None,
        "output_dir": str(output_dir),
    }


# ============================================================
# 以下各步驟的計算包裝（介面只呼叫這些函式）
# ============================================================

import glob
import json

import part_2
import part_3
import part_5
import part_b
import part_4_regression
import part_4_classification
from common import ReportWriter  # noqa: F401  (保留，與舊程式相容)


# Part 3 的模型 catalog 與 Part 5 的 TREE_PARAMS 目前是模組層級可變狀態。
# Streamlit 不同工作階段可同時送出背景工作，因此保護這兩段修改／執行流程。
_MODEL_CONFIG_LOCK = threading.Lock()


def _new_dir(prefix, workspace_id=None):
    """建立不覆蓋舊結果的永久網頁輸出目錄。"""
    root = Path(__file__).resolve().parent / "outputs" / "web"
    safe_workspace = "".join(
        char if char.isalnum() or char in "._-" else "_"
        for char in str(workspace_id or "default")
    ).strip("._")[:100] or "dataset"
    run_name = f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid.uuid4().hex[:8]}"
    out = root / safe_workspace / run_name
    out.mkdir(parents=True, exist_ok=False)
    return out


def new_persistent_output_dir(prefix, workspace_id=None):
    """供網頁清洗流程建立永久保存的成果目錄。"""
    return _new_dir(prefix, workspace_id)


def _images(folder):
    return sorted(str(p) for p in Path(folder).glob("*.png"))


def run_part2(df, setup, workspace_id=None):
    """Part 2 ML 準備度檢查。setup 需含 target、task_type、id_cols、leakage_cols。"""
    out = _new_dir("part2", workspace_id)
    report = MemoryReport(out)
    result = part_2.run_ml_readiness(df, setup, report)
    return {"report_text": report.text(), "ok": result["ok"],
            "recommendations": result.get("recommendations", []),
            "message": result.get("message", ""),
            "output_dir": str(out)}


_ORIGINAL_BUILDS = None


def _reset_part3_builds():
    """還原 Part 3 模型清單的原始建立函式。參數覆寫會修改全域清單，每次執行前後都要還原。"""
    global _ORIGINAL_BUILDS
    if _ORIGINAL_BUILDS is None:
        _ORIGINAL_BUILDS = {t: {n: e["build"] for n, e in d.items()}
                            for t, d in part_3.MODEL_CATALOG.items()}
    for t, d in part_3.MODEL_CATALOG.items():
        for n, e in d.items():
            e["build"] = _ORIGINAL_BUILDS[t][n]


def run_part3(df, setup, df_test=None, overrides=None, workspace_id=None, clustering_params=None):
    """
    Part 3 模型比較。setup 需含 task_type、target、id_cols、leakage_cols、models、split_type、time_col。
    overrides 格式：{模型名稱: {"params": {...}}}，None 表示使用預設參數。
    """
    with _MODEL_CONFIG_LOCK:
        _reset_part3_builds()
        progress.start(len(setup["models"]) * (2 if df_test is not None else 1))
        out = _new_dir("part3", workspace_id)
        report = MemoryReport(out)
        try:
            old_cluster = (part_3.KMEANS_RUNTIME.copy(), part_3.DBSCAN_RUNTIME.copy(),
                           part_3.HIERARCHICAL_RUNTIME.copy())
            if clustering_params:
                part_3.KMEANS_RUNTIME["n_clusters"] = int(clustering_params.get("n_clusters", 3))
                part_3.HIERARCHICAL_RUNTIME["n_clusters"] = int(
                    clustering_params.get("n_clusters", 3))
                part_3.DBSCAN_RUNTIME["eps"] = float(clustering_params.get("eps", 0.5))
                part_3.DBSCAN_RUNTIME["min_samples"] = int(clustering_params.get("min_samples", 5))
            if overrides:
                part_3.apply_model_overrides(setup["task_type"], overrides, report)
            result = part_3.run_model_comparison(df, setup, out, report, df_test=df_test)
        finally:
            if 'old_cluster' in locals():
                part_3.KMEANS_RUNTIME.clear()
                part_3.KMEANS_RUNTIME.update(old_cluster[0])
                part_3.DBSCAN_RUNTIME.clear()
                part_3.DBSCAN_RUNTIME.update(old_cluster[1])
                part_3.HIERARCHICAL_RUNTIME.clear()
                part_3.HIERARCHICAL_RUNTIME.update(old_cluster[2])
            _reset_part3_builds()
    summary_csv = out / "model_comparison_table.csv"
    return {"report_text": report.text(), "ok": result["ok"],
            "message": result.get("message", ""),
            "csv_path": str(summary_csv) if summary_csv.exists() else None,
            "images": _images(out), "output_dir": str(out)}


def run_part5(df, setup, df_test=None, tree_params=None, workspace_id=None):
    """Part 5 決策樹。setup 需含 task_type、target、id_cols、leakage_cols、time_col（可為 None）。
    tree_params：除深度外的樹參數（例如 criterion、min_samples_leaf），None 表示使用預設。"""
    with _MODEL_CONFIG_LOCK:
        out = _new_dir("part5", workspace_id)
        report = MemoryReport(out)
        part_5.TREE_PARAMS.clear()
        part_5.TREE_PARAMS.update(tree_params or {})
        try:
            result = part_5.run_decision_tree(df, setup, out, report, df_test=df_test)
        finally:
            part_5.TREE_PARAMS.clear()
    return {"report_text": report.text(), "ok": result["ok"],
            "message": result.get("message", ""),
            "images": _images(out), "output_dir": str(out)}


def run_part_b(df, choices, source_name="data.csv", workspace_id=None):
    """Part_b 切分與標準化。choices 需含 target、task_type、split_label、split_method、time_col、cutoff、
    imbalance、id_cols、leakage_cols、numeric（{欄位: {transform, scale}}）、categorical（{}）。"""
    out = _new_dir("partb", workspace_id)
    report = MemoryReport(out)
    result = part_b.run_part_b(df, choices, out, report, source_name=source_name)
    return {"report_text": report.text(),
            "train_path": result["train_path"], "test_path": result["test_path"],
            "params_path": result["params_path"],
            "n_train": result["n_train"], "n_test": result["n_test"],
            "output_dir": str(out)}


def run_part4(train_df, test_df, target, task_type, selected, use_grid=False,
              overrides=None, preprocessing=None, user_excluded=None,
              workspace_id=None):
    """
    Part 4 正式訓練（迴歸或分類）。train_df／test_df 為 Part_b 輸出的 *_train_std.csv、*_test_std.csv。
    selected：模型名稱清單（需為該任務 make_catalog 的名稱）。
    """
    progress.start(len(selected))
    out = _new_dir("part4", workspace_id)
    train_path = out / "train_std.csv"
    test_path = out / "test_std.csv"
    train_df.to_csv(train_path, index=False, encoding="utf-8-sig")
    test_df.to_csv(test_path, index=False, encoding="utf-8-sig")
    module = part_4_regression if task_type == "regression" else part_4_classification
    catalog = module.make_catalog()
    report = MemoryReport(out)
    if overrides:
        module.apply_model_overrides(catalog, overrides, report)
    runner = (module.run_part4_regression if task_type == "regression"
              else module.run_part4_classification)
    excluded = list(user_excluded or [])
    if preprocessing:
        time_col = preprocessing.get("choices", {}).get("time_col")
        if time_col and time_col not in excluded:
            excluded.append(time_col)
    result = runner(str(train_path), str(test_path), target, excluded, catalog,
                    selected, use_grid, out / "model", report,
                    preprocessing=preprocessing)
    return {"report_text": report.text(), "ok": result["ok"],
            "comparison": result.get("comparison", []), "output_dir": str(out)}


def predict_new_data(model_artifact, df):
    """使用 Part 4 匯出的模型與其前處理設定，對新的原始資料產生預測。"""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("新資料必須是 pandas DataFrame。")
    if not isinstance(model_artifact, dict) or "pipeline" not in model_artifact:
        raise ValueError("模型檔格式不正確，缺少已訓練的 pipeline。")

    features = model_artifact.get("features", [])
    preprocessing = model_artifact.get("preprocessing")
    if preprocessing is not None:
        X = part_b.transform_new_data(df, preprocessing, features)
    else:
        missing = [c for c in features if c not in df.columns]
        if missing:
            raise ValueError("輸入資料缺少模型特徵欄位：" + "、".join(map(str, missing)))
        X = df.loc[:, features]

    predictions = model_artifact["pipeline"].predict(X)
    label_encoder = model_artifact.get("label_encoder")
    if label_encoder is not None:
        predictions = label_encoder.inverse_transform(predictions)
    return pd.DataFrame({"預測值": predictions}, index=df.index)
