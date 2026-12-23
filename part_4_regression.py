"""
Part4_Model_Training-Regression.py — 正式模型訓練與測試評估（迴歸）
用途：在 Part 0b 已切分、已標準化的資料上，訓練迴歸模型並儲存，
      於測試集做最後評估（MAE、RMSE、R²、通過率）。

流程
1. 選擇 Part 0b 產生的訓練檔與測試檔。
2. 選擇 Target（數值欄位）與要訓練的模型（可多選）。
3. 選擇參數方式：課堂預設參數，或 GridSearchCV 在訓練集上做最多 5 折交叉驗證調參（小樣本會減少折數）。
4. 每個模型：訓練 → 訓練集與測試集評估 → 儲存模型。
5. 輸出比較表。

設計原則
1. 測試集只在最後評估一次，不參與調參與選模型。
2. 數值缺失以訓練集中位數補值（測試集只套用訓練集的中位數）。
3. 類別／文字特徵由訓練 Pipeline 補值與 One-Hot；測試或新資料的未知類別會安全忽略。
4. 通過率定義同 Part 3：|實際 − 估計| ÷ |實際| ≤ 25% 視為通過。

需與 common.py 放在同一資料夾。
必要套件：
    python -m pip install pandas numpy scikit-learn joblib
    python -m pip install xgboost lightgbm   # 若要使用這兩個模型
"""

import progress
from pathlib import Path
from datetime import datetime
import glob
import json

import numpy as np
import pandas as pd
from common import suggest_excluded_columns, text_columns_to_review, ask_multi_choice_default
import joblib

from sklearn.model_selection import GridSearchCV, KFold, GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor,
    AdaBoostRegressor, GradientBoostingRegressor,
)
from model_preprocessing import build_feature_pipeline

from common import (
    load_state, record_step, step_gate, dataset_stem,
    output_dir as make_output_dir,
    ReportWriter, format_table, section, ask_choice, ask_multi_choice,
    ask_multi_choice_index,
    PASS_ERROR_THRESHOLD, PASS_RATE_REQUIRED,
)

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
    XGB_ERROR = ""
except Exception as e:
    HAS_XGB = False
    XGB_ERROR = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
    LGBM_ERROR = ""
except Exception as e:
    HAS_LGBM = False
    LGBM_ERROR = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__



# ============================================================
# 0. 使用者設定
# ============================================================

REPORT_FILENAME = "Model_Training_Report.txt"
COMPARISON_CSV_FILENAME = "model_training_comparison.csv"
MODEL_CONFIG_FILENAME = "model_config.json"   # 可選：各模型的參數與 GridSearch 搜尋範圍
STANDARD_PARAMS_FILENAME = "standardization_params.json"   # Part_b 的設定檔（讀取時間欄位等資訊）

RANDOM_STATE = 101
CV_FOLDS = 5


# ============================================================
# 1. 模型目錄（預設參數沿用分類版的課堂設定；grid 為 GridSearchCV 搜尋範圍）
# ============================================================

def make_catalog():
    return {
        "DNN (MLP)": {
            "build": lambda: MLPRegressor(
                hidden_layer_sizes=(100,), activation="relu", solver="adam",
                learning_rate_init=0.001, alpha=0.0001, max_iter=500, random_state=1),
            "grid": {"hidden_layer_sizes": [(64, 32), (100,), (128, 64, 32)], "alpha": [1e-4, 1e-3, 1e-2],
                     "learning_rate_init": [1e-3, 1e-2]},
            "note": "多層神經網路（sklearn MLP）；需標準化",
            "available": True,
        },
        "Decision Tree": {
            "build": lambda: DecisionTreeRegressor(
                criterion="squared_error", max_depth=5, min_samples_leaf=1, random_state=RANDOM_STATE),
            "grid": {"max_depth": [3, 5, 10, None], "min_samples_leaf": [1, 5, 10, 20]},
            "note": "單一決策樹",
            "available": True,
        },
        "Random Forest": {
            "build": lambda: RandomForestRegressor(
                n_estimators=200, max_depth=5, min_samples_leaf=1,
                max_features="sqrt", bootstrap=True, random_state=15, n_jobs=-1),
            "grid": {"n_estimators": [100, 300], "max_depth": [5, 10, None], "min_samples_leaf": [1, 5],
                     "max_features": ["sqrt", "log2"]},
            "note": "Bagging＋Tree",
            "available": True,
        },
        "ExtraTrees": {
            "build": lambda: ExtraTreesRegressor(
                n_estimators=200, max_depth=4, min_samples_leaf=1,
                max_features="log2", bootstrap=False, random_state=20, n_jobs=-1),
            "grid": {"n_estimators": [100, 300], "max_depth": [10, None], "min_samples_leaf": [1, 5]},
            "note": "Bagging 變形，分裂點隨機產生",
            "available": True,
        },
        "AdaBoost": {
            "build": lambda: AdaBoostRegressor(
                n_estimators=50, learning_rate=1.0, random_state=RANDOM_STATE),
            "grid": {"n_estimators": [50, 100, 200], "learning_rate": [0.5, 1.0]},
            "note": "Boosting，提高誤差較大樣本的權重",
            "available": True,
        },
        "Gradient Boosting": {
            "build": lambda: GradientBoostingRegressor(
                n_estimators=100, learning_rate=0.1, max_depth=3, subsample=1.0,
                random_state=RANDOM_STATE),
            "grid": {"n_estimators": [100, 300], "learning_rate": [0.05, 0.1], "max_depth": [3, 5],
                     "subsample": [0.8, 1.0]},
            "note": "Boosting，擬合殘差",
            "available": True,
        },
        "XGBoost": {
            "build": lambda: XGBRegressor(
                n_estimators=100, learning_rate=0.3, max_depth=6, subsample=1.0,
                colsample_bytree=1.0, reg_alpha=0, reg_lambda=1,
                min_child_weight=1, random_state=0, n_jobs=-1),
            "grid": {"max_depth": [3, 6], "learning_rate": [0.1, 0.3]},
            "note": "Boosting，二階梯度與正則化",
            "available": HAS_XGB,
        },
        "LightGBM": {
            "build": lambda: LGBMRegressor(
                num_leaves=30, min_child_samples=200, n_estimators=300, learning_rate=0.1,
                max_depth=-1, subsample=1.0, subsample_freq=0, colsample_bytree=1.0,
                random_state=RANDOM_STATE, verbose=-1),
            "grid": {"num_leaves": [15, 31, 63], "min_child_samples": [20, 100, 200]},
            "note": "Boosting，葉子優先生長",
            "available": HAS_LGBM,
        },
    }


# ============================================================
# 2. 資料讀取與檢查
# ============================================================

def find_pairs(folder):
    pairs = {}
    for train_path in sorted(glob.glob(str(Path(folder) / "*_train_std.csv"))):
        stem = Path(train_path).name[: -len("_train_std.csv")]
        test_path = Path(folder) / f"{stem}_test_std.csv"
        if test_path.exists():
            pairs[stem] = (train_path, str(test_path))
    return pairs


def read_part_b_choices(folder, report):
    """讀取 Part_b 的設定（time_col 等）；找不到或格式錯誤時回傳空字典。"""
    path = Path(folder) / STANDARD_PARAMS_FILENAME
    if not path.exists():
        report.write("未找到 Part_b 設定檔，將不預設排除任何欄位。")
        return {}
    try:
        choices = json.loads(path.read_text(encoding="utf-8")).get("choices", {})
    except (json.JSONDecodeError, AttributeError) as error:
        report.write(f"Part_b 設定檔讀取失敗（{error}），將不預設排除任何欄位。")
        return {}
    report.write(f"已讀取 Part_b 設定檔：{path.resolve()}")
    return choices


def choose_exclusions(train_head, target, part_b_choices, report):
    """互動選擇要排除的特徵：先處理 Part_b 的時間欄位，再由使用者多選其他欄位。"""
    candidates = [c for c in train_head.columns if c != target]
    excluded = []
    time_col = part_b_choices.get("time_col")
    if time_col in candidates:
        excluded.append(time_col)
        report.write(f"時間欄位「{time_col}」沿用 Part_b 的設定，已排除（只用於切分，不作為特徵）。")
    remaining = [c for c in candidates if c not in excluded]
    suggested, reasons = suggest_excluded_columns(train_head, remaining)
    for col, count in text_columns_to_review(
            train_head, [c for c in remaining if c not in suggested]):
        report.write(f"提醒：字串欄位「{col}」唯一值多，若為 ID 或不需要，請排除（否則會產生大量類別欄位）。")
    extra = ask_multi_choice_default(
        "請選擇要額外排除的欄位（系統已先預設排除 ID 類欄位，可自行修改）：",
        remaining, suggested, reasons)
    return excluded + [c for c in extra if c not in excluded]


def resolve_target(part_b_choices, allowed, question, report, expected_task):
    """優先沿用 Part_b 已選的 Target；若不存在、不在可選範圍、或任務類型不符，才改為詢問。"""
    target = part_b_choices.get("target")
    task = part_b_choices.get("task_type")
    if target in allowed and (task is None or task == expected_task):
        report.write(f"Target 沿用 Part_b 的設定：{target}")
        return target
    if target and task and task != expected_task:
        report.write(f"提醒：Part_b 的任務類型為 {task}，與本程式（{expected_task}）不符，改為詢問 Target。")
    return ask_choice(question, allowed)


def load_split(train_path, test_path, target, report, user_excluded=()):
    train = pd.read_csv(train_path, encoding="utf-8-sig")
    test = pd.read_csv(test_path, encoding="utf-8-sig")
    if target not in train.columns or target not in test.columns:
        raise ValueError(f"訓練檔或測試檔缺少 Target 欄位「{target}」。")
    if set(train.columns) != set(test.columns):
        raise ValueError("訓練檔與測試檔的欄位不一致，請確認兩者來自同一次 Part 0b 輸出。")
    if not pd.api.types.is_numeric_dtype(train[target]):
        raise ValueError(f"Target「{target}」不是數值欄位，迴歸無法使用。")

    features = [c for c in train.columns if c != target and c != "_orig_id"]
    allowed_features = [c for c in features if c not in user_excluded]
    numeric = [c for c in allowed_features
               if pd.api.types.is_numeric_dtype(train[c])
               and not pd.api.types.is_bool_dtype(train[c])]
    categorical = [c for c in allowed_features if c not in numeric]
    if not allowed_features:
        raise ValueError("沒有可用的特徵欄位（Target 以外的欄位皆已排除）。")

    X_train, y_train = train[allowed_features], train[target]
    X_test, y_test = test[allowed_features], test[target]
    keep_tr = y_train.notna()
    keep_te = y_test.notna()
    X_train, y_train = X_train.loc[keep_tr], y_train.loc[keep_tr]
    X_test, y_test = X_test.loc[keep_te], y_test.loc[keep_te]

    section(report, "【1. 資料與特徵】")
    report.write(format_table(
        ["項目", "內容"],
        [["訓練檔", Path(train_path).name],
         ["測試檔", Path(test_path).name],
         ["Target", target],
         ["訓練筆數", f"{len(X_train):,}"],
         ["測試筆數", f"{len(X_test):,}"],
         ["數值特徵數", f"{len(numeric):,}"],
         ["類別／文字特徵數（One-Hot）", f"{len(categorical):,}"],
         ["排除的欄位（時間欄位＋額外選取）", ", ".join(c for c in user_excluded if c in train.columns) or "無"],
         ["Target 範圍（訓練集）", f"{y_train.min():.4g} ～ {y_train.max():.4g}"]],
        ["left", "left"],
    ))
    report.write("說明：數值缺失以訓練 fold 的中位數補值；類別缺失以訓練 fold 的眾數補值，再做 One-Hot。"
                 "測試集與新資料只套用訓練資料學到的轉換；未知類別會忽略為全 0。")
    groups = None
    if "_orig_id" in train.columns:
        g = train.loc[X_train.index, "_orig_id"]
        if g.duplicated().any():
            groups = g.to_numpy()  # 過採樣複製品：CV 以原始列分組，防跨 fold 洩漏
    return X_train, y_train, X_test, y_test, numeric, categorical, allowed_features, groups


# ============================================================
# 3. 訓練與評估
# ============================================================

def build_pipeline(model, numeric_columns, categorical_columns):
    return build_feature_pipeline(model, numeric_columns, categorical_columns)


def _to_tuples(value):
    """JSON 無 tuple；hidden_layer_sizes 等需要 tuple，這裡把 list 轉回 tuple。"""
    if isinstance(value, list):
        return tuple(_to_tuples(v) for v in value)
    return value


def write_config_template(catalog):
    """設定檔不存在時，產生範本（搜尋範圍預填，params 留空，可自行填寫）。"""
    template = {
        "_說明": ("params 填入要覆寫的模型參數（鍵名需與 sklearn 相同）；"
                  "grid 為 GridSearchCV 搜尋範圍。以 _ 開頭的鍵會被忽略。"),
    }
    for name, entry in catalog.items():
        template[name] = {"params": {}, "grid": entry.get("grid", {})}
    Path(MODEL_CONFIG_FILENAME).write_text(
        json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")


def apply_model_config(catalog, report):
    """讀取 model_config.json；檔案不存在時產生範本。實際覆寫由 apply_model_overrides 完成。"""
    path = Path(MODEL_CONFIG_FILENAME)
    if not path.exists():
        write_config_template(catalog)
        report.write(f"未找到 {MODEL_CONFIG_FILENAME}，已產生範本；本次使用預設參數。")
        return {}
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{MODEL_CONFIG_FILENAME} 格式錯誤：{error}") from error
    report.write(f"已讀取模型設定檔：{path.resolve()}")
    return apply_model_overrides(catalog, cfg, report)


def apply_model_overrides(catalog, overrides, report):
    """
    以字典覆寫 catalog 的參數與 GridSearchCV 搜尋範圍（設定檔與 Streamlit 共用）。
    overrides 格式：{模型名稱: {"params": {...}, "grid": {...}}}；以 _ 開頭的鍵忽略。
    回傳 {模型名稱: {"params": 已套用參數, "grid": 已套用搜尋範圍}}。
    """
    report.write("提醒：參數應依訓練集的交叉驗證選定；若依測試集準確率或 RMSE 挑選，測試結果會偏樂觀。")
    applied = {}

    for name, spec in overrides.items():
        if name.startswith("_"):
            continue
        if name not in catalog:
            report.write(f"提醒：設定中的模型「{name}」不存在，已忽略。")
            continue
        entry = catalog[name]
        if not entry["available"]:
            report.write(f"提醒：「{name}」未安裝對應套件，設定略過。")
            continue

        params = {k: _to_tuples(v) for k, v in spec.get("params", {}).items()}
        grid = {k: _to_tuples(v) for k, v in spec.get("grid", {}).items()}
        try:
            trial = entry["build"]()
            valid_keys = set(trial.get_params(deep=True).keys())
            bad = [k for k in list(params) + list(grid) if k not in valid_keys]
            if bad:
                report.write(f"提醒：「{name}」的參數名稱不是 sklearn 認可的鍵，已略過此模型的設定：{bad}")
                continue
            trial.set_params(**params)
        except Exception as error:
            report.write(f"提醒：「{name}」參數設定失敗（{type(error).__name__}: {error}），已略過此模型的設定。")
            continue

        orig_build = entry["build"]
        if params:
            entry["build"] = (lambda ob=orig_build, p=params: ob().set_params(**p))
        if grid:
            entry["grid"] = grid
        applied[name] = {"params": params, "grid": grid}
        report.write(f"已套用「{name}」：參數 {params or '沿用預設'}；"
                     f"搜尋範圍 {grid or '沿用預設'}")
    return applied


def train_model(entry, X_train, y_train, use_grid, numeric_columns,
                categorical_columns, groups=None):
    pipe = build_pipeline(entry["build"](), numeric_columns, categorical_columns)
    if not use_grid:
        pipe.fit(X_train, y_train)
        return pipe, None
    n_splits = min(CV_FOLDS, len(y_train))
    if n_splits < 2:
        raise ValueError("迴歸 GridSearchCV 至少需要 2 筆訓練資料。")
    grid = {f"model__{k}": v for k, v in entry["grid"].items()}
    cv = (GroupKFold(n_splits=min(n_splits, len(set(groups)))) if groups is not None
          else KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE))
    needs_dense = any(step_name == "dense" for step_name, _ in pipe.steps)
    search = GridSearchCV(pipe, grid, cv=cv,
                          scoring="neg_root_mean_squared_error",
                          n_jobs=1 if needs_dense else -1, error_score="raise")
    search.fit(X_train, y_train, groups=groups)
    return search.best_estimator_, {
        "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
        "cv_rmse": float(-search.best_score_),
        "cv_folds": n_splits,
    }


def pass_rate(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = y_true != 0
    if not valid.any():
        return np.nan
    err = np.abs(y_true[valid] - y_pred[valid]) / np.abs(y_true[valid])
    return float((err <= PASS_ERROR_THRESHOLD).mean())


def evaluate_model(name, pipe, X_train, y_train, X_test, y_test, report):
    metrics = {}
    for prefix, X_, y_ in (("train", X_train, y_train), ("test", X_test, y_test)):
        pred = pipe.predict(X_)
        metrics[f"{prefix}_MAE"] = mean_absolute_error(y_, pred)
        metrics[f"{prefix}_RMSE"] = float(np.sqrt(mean_squared_error(y_, pred)))
        metrics[f"{prefix}_R2"] = r2_score(y_, pred)
        metrics[f"{prefix}_PassRate"] = pass_rate(y_, pred)

    section(report, f"【模型：{name}】")
    report.write(format_table(
        ["指標", "訓練集", "測試集", "差距（訓練－測試）"],
        [[m,
          f"{metrics['train_' + m]:.4f}",
          f"{metrics['test_' + m]:.4f}",
          f"{metrics['train_' + m] - metrics['test_' + m]:+.4f}"]
         for m in ["MAE", "RMSE", "R2", "PassRate"]],
        ["left", "right", "right", "right"],
    ))
    report.write(f"通過率：誤差 ≤ {PASS_ERROR_THRESHOLD:.0%} 的比例，"
                 f"教材門檻為 {PASS_RATE_REQUIRED:.0%}。")
    return metrics


# ============================================================
# 4. 主流程
# ============================================================

def run_part4_regression(train_path, test_path, target, user_excluded, catalog,
                         selected, use_grid, output_dir, report,
                         preprocessing=None):
    """Part 4 迴歸正式訓練與測試（不含問答）。回傳 dict：ok、comparison、features。"""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    X_train, y_train, X_test, y_test, numeric, categorical, features, groups = load_split(
        train_path, test_path, target, report, user_excluded)

    rows, comparison = [], []
    for name in selected:
        report.write(f"\n訓練中：{name} ...")
        progress.step(f"訓練：{name}")
        pipe, search_info = train_model(
            catalog[name], X_train, y_train, use_grid, numeric, categorical, groups=groups,
        )
        if search_info:
            report.write(f"GridSearchCV 最佳參數：{search_info['best_params']}")
            report.write(f"交叉驗證：{search_info['cv_folds']} 折；"
                         f"平均 RMSE：{search_info['cv_rmse']:.4f}")
        m = evaluate_model(name, pipe, X_train, y_train, X_test, y_test, report)

        model_path = output_dir / f"model_{name.replace(' ', '_').replace('/', '_')}.joblib"
        joblib.dump({"pipeline": pipe, "features": features, "target": target,
                     "preprocessing": preprocessing}, model_path)
        report.write(f"模型已儲存：{model_path.resolve()}")

        rows.append([name, f"{m['test_MAE']:.4f}", f"{m['test_RMSE']:.4f}",
                     f"{m['test_R2']:.4f}", f"{m['test_PassRate']:.4f}",
                     "-" if search_info is None else f"{search_info['cv_rmse']:.4f}"])
        comparison.append({"model": name, **m,
                           "cv_rmse": None if search_info is None else search_info["cv_rmse"]})

    section(report, "【2. 模型比較（測試集）】")
    report.write(format_table(
        ["模型", "MAE", "RMSE", "R²", "通過率", "CV RMSE"],
        rows, ["left"] + ["right"] * 5))
    report.write("說明：排名建議以測試集通過率為主，同分以 RMSE 較小者為優。"
                 "測試集僅用於最後評估，未參與參數選擇。")
    pd.DataFrame(comparison).to_csv(output_dir / COMPARISON_CSV_FILENAME,
                                    index=False, encoding="utf-8-sig")
    report.write(f"比較表已輸出：{(output_dir / COMPARISON_CSV_FILENAME).resolve()}")

    return {"ok": True, "message": "", "comparison": comparison, "features": features}


def find_part_b_folder(state):
    """從流程狀態找出最近一次 Part_b 的輸出資料夾（outputs/<資料名>/part_b）。"""
    for entry in reversed(state.get("history", [])):
        if entry.get("step") == "part_b" and entry.get("output"):
            return Path(entry["output"]).parent
    return None


def main():
    state = load_state()
    gate = step_gate("Part4 迴歸正式訓練")
    if gate == "quit":
        print("已結束流程。")
        return
    if gate == "skip":
        print("已跳過本步驟。")
        return

    folder = find_part_b_folder(state)
    if folder is None or not folder.exists():
        print("找不到 Part_b 的輸出，請先執行 Part_b。")
        return
    output_dir = make_output_dir(folder.parent.name, "part4_regression")
    report = ReportWriter(output_dir / REPORT_FILENAME)

    try:
        report.write("正在搜尋 Part 0b 的輸出檔……")
        pairs = find_pairs(folder)
        if not pairs:
            report.write(f"錯誤：在「{folder}」找不到 *_train_std.csv 與 *_test_std.csv，"
                         "請先執行 Part 0b。")
            return

        section(report, "Model Training（迴歸，正式訓練與測試）")
        report.write(f"執行時間：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        if len(pairs) == 1:
            stem = next(iter(pairs))
            report.write(f"Part_b 輸出只有一組資料，自動使用：{stem}")
        else:
            stem = ask_choice("請選擇 Part_b 輸出的資料：", list(pairs.keys()))
        train_path, test_path = pairs[stem]

        train_head = pd.read_csv(train_path, encoding="utf-8-sig", nrows=5)
        numeric_cols = [c for c in train_head.columns
                        if pd.api.types.is_numeric_dtype(train_head[c])]
        part_b_choices = read_part_b_choices(folder, report)
        if part_b_choices.get("task_type") == "classification":
            report.write("錯誤：Part_b 的任務類型為「分類」，此輸出無法用於迴歸版。"
                         "請回到 Part_b 選擇「迴歸」任務並指定數值型 Target，或改用 Part4 分類版。")
            return
        target = resolve_target(part_b_choices, numeric_cols,
                                "請選擇 Target（Y）數值欄位：", report, "regression")
        user_excluded = choose_exclusions(train_head, target, part_b_choices, report)

        catalog = make_catalog()
        apply_model_config(catalog, report)
        names = list(catalog.keys())
        labels = [f"{n}｜{catalog[n]['note']}" + ("" if catalog[n]["available"] else "（未安裝，略過）")
                  for n in names]
        picked = ask_multi_choice_index("請選擇要訓練的模型（可多選）：", labels, allow_empty=False)
        selected = [names[i] for i in picked if catalog[names[i]]["available"]]
        if not selected:
            report.write("沒有可訓練的模型（所選模型未安裝對應套件）。")
            return

        mode = ask_choice("請選擇參數方式：",
                          ["課堂預設參數", "GridSearchCV 調參（最多 5 折交叉驗證，較慢）"])
        use_grid = mode.startswith("GridSearchCV")

        result = run_part4_regression(
            train_path, test_path, target, user_excluded, catalog,
            selected, use_grid, output_dir, report)
        if not result["ok"]:
            report.write(result["message"])
            return
        report.write(f"TXT 報告已輸出：{(output_dir / REPORT_FILENAME).resolve()}")
        record_step(state, "part4_regression", output_dir / REPORT_FILENAME, note=f"輸入：{stem}")

    except Exception as error:
        report.write("\n程式執行時發生錯誤：")
        report.write(f"{type(error).__name__}: {error}")
        raise
    finally:
        report.close()


if __name__ == "__main__":
    main()
