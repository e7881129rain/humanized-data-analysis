"""
DecisionTree_Decision_Support.py — 決策樹（管理決策用）
用途：以決策樹呈現「哪些條件組合會導致哪種結果」，輸出可直接閱讀的規則，
      並以深度對照與 K 折穩定性檢查，協助判斷規則是否可信。

設計原則
1. 任務類型（分類／迴歸）與 Target、ID、Leakage 欄位皆以 input() 互動選擇。
2. 深度自動選擇：對 1 到 8 層逐一比較，取「接近最佳且最淺」的深度。
3. 規則以文字呈現，每條規則標示樣本數與占比；樣本不足者加註提醒。
4. 以 K 折檢查變數重要性與前兩層分裂的穩定性，區分穩定規則與偶發規則。
5. 本程式描述資料中的關聯，不推論因果；準確率僅作參考。
6. 不清洗資料、不做模型比較；模型比較交由 Part 3。

需與 common.py 放在同一資料夾。
必要套件：
    python -m pip install pandas numpy matplotlib scikit-learn
"""

from pathlib import Path
from datetime import datetime
import glob
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import (
    DecisionTreeClassifier, DecisionTreeRegressor, export_text, plot_tree,
)
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

from common import (
    ReportWriter, load_data, format_table, section,
    is_datetime_like, ask_choice, ask_multi_choice,
    load_state, save_state, record_step, step_gate, choose_input, dataset_stem,
    output_dir as make_output_dir,
    saved_setup, save_setup, ask_reuse_setup,
)

matplotlib.rcParams["axes.unicode_minus"] = False


# ============================================================
# 0. 使用者設定
# ============================================================

# 輸入檔由流程選擇（common.choose_input），輸出位置為 outputs/<資料名>/part_5/
STEP_NAME = "part_5"
REPORT_FILENAME = "Decision_Tree_Report.txt"
DEPTH_PLOT_FILENAME = "decision_tree_depth_curve.png"
TREE_PLOT_FILENAME = "decision_tree_structure.png"

RANDOM_STATE = 42
TEST_SIZE = 0.2
# 深度選擇用的驗證集比例（從訓練集內切出；測試集不參與深度選擇）
VAL_SIZE = 0.2
CV_FOLDS = 5

# 深度搜尋範圍
DEPTH_CANDIDATES = list(range(1, 9))

# 自動選深度的容許範圍（經驗值，待確認）
#   分類：測試準確率與最佳值相差 <= 此值，視為接近最佳
#   迴歸：測試 RMSE 與最佳值相差比例 <= 此值，視為接近最佳
TOLERANCE_CLS = 0.01
TOLERANCE_REG = 0.01

# 葉節點訓練樣本數低於此值，規則標示「樣本不足，僅供參考」（經驗值，待確認）
MIN_LEAF_SAMPLES = 30

# 樹狀圖只顯示前幾層，避免圖過大
PLOT_DISPLAY_DEPTH = 3

# 分類目標唯一值超過此數量時提醒
CLASS_COUNT_WARN = 20


# ============================================================
# 1. 互動選擇
# ============================================================

def interactive_setup(df, preset=None):
    """互動選擇任務、Target、ID、Leakage；preset 為共用設定，有值時沿用不再問。"""
    preset = preset or {}
    task_options = ["分類（classification）", "迴歸（regression）"]
    if preset.get("task_type") in ("classification", "regression"):
        task_type = preset["task_type"]
        print(f"任務類型沿用共用設定：{task_type}")
    else:
        task_choice = ask_choice("請選擇任務類型：", task_options)
        task_type = "classification" if task_choice == task_options[0] else "regression"

    columns = list(df.columns)
    if preset.get("target") in columns:
        target = preset["target"]
        print(f"Target 沿用共用設定：{target}")
    else:
        target = ask_choice("請選擇 Target（Y）欄位：", columns)

    if task_type == "regression" and not pd.api.types.is_numeric_dtype(df[target].dropna()):
        raise ValueError(f"迴歸任務的 Target「{target}」必須為數值欄位。")

    feature_pool = [c for c in columns if c != target]
    if "id_cols" in preset:
        id_cols = [c for c in preset["id_cols"] if c in feature_pool]
        leakage_cols = [c for c in preset.get("leakage_cols", [])
                        if c in feature_pool and c not in id_cols]
        print(f"ID 欄位沿用共用設定：{', '.join(id_cols) or '無'}；"
              f"Leakage 欄位沿用共用設定：{', '.join(leakage_cols) or '無'}")
    else:
        id_cols = ask_multi_choice("請選擇 ID 欄位（可多選，不作為特徵）：", feature_pool)
        remaining = [c for c in feature_pool if c not in id_cols]
        leakage_cols = ask_multi_choice(
            "請選擇疑似 Leakage 欄位（可多選，不作為特徵）：", remaining)

    return {
        "task_type": task_type,
        "target": target,
        "id_cols": id_cols,
        "leakage_cols": leakage_cols,
    }


# ============================================================
# 2. 資料準備
# ============================================================

def prepare_data(df, setup, report):
    """排除 ID、Leakage 與 Target 後取得特徵；刪除 Target 缺失列；日期欄位轉為數值。"""
    excluded = set([setup["target"]] + setup["id_cols"] + setup["leakage_cols"])
    if setup.get("time_col"):
        excluded.add(setup["time_col"])
    feature_cols = [c for c in df.columns if c not in excluded]
    if not feature_cols:
        raise ValueError("排除 Target、ID、Leakage 後，沒有可用的特徵欄位。")

    data = df[feature_cols + [setup["target"]]].copy()
    before = len(data)
    data = data.dropna(subset=[setup["target"]]).reset_index(drop=True)
    dropped = before - len(data)

    X = data[feature_cols].copy()
    for col in feature_cols:
        if is_datetime_like(X[col]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dt = pd.to_datetime(X[col], errors="coerce")
            X[col] = dt.astype("int64") // 10**9
            X.loc[dt.isna(), col] = np.nan

    if setup["task_type"] == "classification":
        y = data[setup["target"]].astype(str)
        n_classes = int(y.nunique())
        if n_classes < 2:
            raise ValueError("分類任務至少需要兩個類別。")
    else:
        y = pd.to_numeric(data[setup["target"]], errors="coerce").astype(float)
        keep = y.notna()
        X, y = X.loc[keep].reset_index(drop=True), y.loc[keep].reset_index(drop=True)
        n_classes = None

    section(report, "【1. 資料摘要】")
    rows = [
        ["Target 欄位缺失而排除的列", f"{dropped:,}"],
        ["建模樣本數", f"{len(y):,}"],
        ["特徵欄位數（原始）", f"{len(feature_cols):,}"],
        ["數值特徵", f"{X.select_dtypes(include=[np.number]).shape[1]:,}"],
        ["類別特徵", f"{X.shape[1] - X.select_dtypes(include=[np.number]).shape[1]:,}"],
    ]
    if n_classes is not None:
        rows.append(["Target 類別數", f"{n_classes:,}"])
    report.write(format_table(["項目", "數量"], rows, ["left", "right"]))
    if n_classes is not None and n_classes > CLASS_COUNT_WARN:
        report.write(f"提醒：Target 類別數 {n_classes:,} 偏多，規則可能難以閱讀，請確認任務設定。")
    return X, y


def build_preprocessor(X):
    """數值欄位以中位數補值；類別欄位以眾數補值後 One-Hot 編碼。"""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    transformers = []
    if num_cols:
        transformers.append((
            "num",
            SimpleImputer(strategy="median", keep_empty_features=True),
            num_cols,
        ))
    if cat_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            cat_cols,
        ))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def original_feature_name(transformed_name, original_cols):
    """將 One-Hot 後的欄位名稱（如 gender_F）還原為原始欄位名稱（如 gender）。"""
    candidates = [c for c in original_cols
                  if transformed_name == c or transformed_name.startswith(c + "_")]
    return max(candidates, key=len) if candidates else transformed_name


# ============================================================
# 3. 模型與評估
# ============================================================

# 除深度以外的樹參數（網頁版可調；由 core.run_part5 設定，結束後清空）。深度仍由驗證集自動選定。
TREE_PARAMS = {}


def make_tree(task_type, depth):
    if task_type == "classification":
        return DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE, **TREE_PARAMS)
    return DecisionTreeRegressor(max_depth=depth, random_state=RANDOM_STATE, **TREE_PARAMS)


def primary_value(model, X, y, task_type):
    """分類回傳準確率（越高越好）；迴歸回傳 RMSE（越低越好）。"""
    pred = model.predict(X)
    if task_type == "classification":
        return float(accuracy_score(y, pred))
    return float(np.sqrt(mean_squared_error(y, pred)))


def validate_stratified_split(y, test_size, stage):
    """在分類切分前檢查類別筆數與兩側容量。"""
    counts = y.value_counts(dropna=True)
    n_classes = len(counts)
    n_test = int(np.ceil(len(y) * test_size))
    n_train = len(y) - n_test
    too_small = counts[counts < 2]
    if n_classes < 2 or len(too_small) or n_test < n_classes or n_train < n_classes:
        details = []
        if n_classes < 2:
            details.append("Target 少於 2 個類別")
        if len(too_small):
            details.append("少於 2 筆的類別：" + ", ".join(
                f"{label!r}（{int(count)} 筆）" for label, count in too_small.head(5).items()
            ))
        if n_test < n_classes or n_train < n_classes:
            details.append(f"切分容量為訓練 {n_train} 筆、驗證 {n_test} 筆，共 {n_classes} 類")
        raise ValueError(
            f"{stage}無法進行分層切分（" + "；".join(details) + "）。"
            "請增加少數類別資料或調整資料切分比例。"
        )


def primary_name(task_type):
    return "Accuracy" if task_type == "classification" else "RMSE"


def depth_comparison(X_tr, y_tr, X_te, y_te, task_type):
    rows = []
    for depth in DEPTH_CANDIDATES:
        model = make_tree(task_type, depth).fit(X_tr, y_tr)
        rows.append({
            "depth": depth,
            "train": primary_value(model, X_tr, y_tr, task_type),
            "test": primary_value(model, X_te, y_te, task_type),
        })
    return rows


def choose_depth(rows, task_type):
    """
    自動選深度：先找出測試表現最佳值，再取容許範圍內最淺的深度。
    分類：測試準確率 >= 最佳值 - TOLERANCE_CLS
    迴歸：測試 RMSE <= 最佳值 × (1 + TOLERANCE_REG)
    """
    tests = np.array([r["test"] for r in rows])
    if task_type == "classification":
        best = tests.max()
        eligible = [r["depth"] for r, v in zip(rows, tests) if v >= best - TOLERANCE_CLS]
    else:
        best = tests.min()
        eligible = [r["depth"] for r, v in zip(rows, tests) if v <= best * (1 + TOLERANCE_REG)]
    return min(eligible), best, eligible


def write_depth_table(rows, task_type, chosen, report):
    section(report, "【2. 深度對照表（訓練集與驗證集）】")
    name = primary_name(task_type)
    if task_type == "classification":
        gap_label = "差距 訓練−驗證（正值表示過擬合）"
    else:
        gap_label = "差距 驗證−訓練（正值表示過擬合）"

    table_rows = []
    for r in rows:
        if task_type == "classification":
            gap = r["train"] - r["test"]
        else:
            gap = r["test"] - r["train"]
        mark = "← 選定" if r["depth"] == chosen else ""
        table_rows.append([
            str(r["depth"]),
            f"{r['train']:.4f}",
            f"{r['test']:.4f}",
            f"{gap:+.4f}",
            mark,
        ])
    report.write(format_table(
        ["最大深度", f"訓練 {name}", f"驗證 {name}", gap_label, ""],
        table_rows,
        ["right", "right", "right", "right", "left"],
    ))


def plot_depth_curve(rows, task_type, output_dir, report):
    depths = [r["depth"] for r in rows]
    train_vals = [r["train"] for r in rows]
    test_vals = [r["test"] for r in rows]
    name = primary_name(task_type)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(depths, train_vals, marker="o", label=f"Train {name}")
    ax.plot(depths, test_vals, marker="s", label=f"Validation {name}")
    ax.set_xlabel("Max depth of tree")
    ax.set_ylabel(name)
    ax.set_title(f"Decision Tree: Train vs Test {name} by Depth")
    ax.set_xticks(depths)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = Path(output_dir) / DEPTH_PLOT_FILENAME
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    report.write(f"深度對照圖已輸出：{path.resolve()}")


def write_depth_decision(chosen, best, eligible, task_type, report):
    section(report, "【3. 深度選擇說明】")
    name = primary_name(task_type)
    if task_type == "classification":
        tol_text = f"驗證準確率 >= 最佳值 {best:.4f} − {TOLERANCE_CLS:.2f}"
    else:
        tol_text = f"驗證 RMSE <= 最佳值 {best:.4f} × (1 + {TOLERANCE_REG:.0%})"
    report.write(f"選擇方式：在搜尋範圍 {DEPTH_CANDIDATES[0]} 至 {DEPTH_CANDIDATES[-1]} 層內，"
                 f"取「{tol_text}」且最淺的深度。")
    report.write(f"符合條件的深度：{eligible}")
    report.write(f"選定深度：{chosen}（驗證 {name} 的最佳值為 {best:.4f}）")
    report.write(
        "理由：淺的樹規則較少、較容易解釋，且較不容易只記住訓練資料的雜訊。"
        "容許範圍與搜尋範圍皆為經驗值，待確認。"
    )
    if chosen == DEPTH_CANDIDATES[-1]:
        report.write("提醒：選定深度已達搜尋範圍上限，表現可能仍在改善，可考慮擴大搜尋範圍。")


def write_final_metrics(model, X_tr, y_tr, X_te, y_te, task_type, chosen, report):
    section(report, "【4. 最終模型表現（測試集）】")
    rows = [["選定深度", str(chosen)],
            ["葉節點數", f"{model.get_n_leaves():,}"],
            ["訓練樣本數", f"{len(y_tr):,}"],
            ["測試樣本數", f"{len(y_te):,}"]]
    if task_type == "classification":
        rows.append(["測試 Accuracy", f"{accuracy_score(y_te, model.predict(X_te)):.4f}"])
    else:
        pred = model.predict(X_te)
        rows.append(["測試 RMSE", f"{np.sqrt(mean_squared_error(y_te, pred)):.4f}"])
        rows.append(["測試 R²", f"{r2_score(y_te, pred):.4f}"])
    report.write(format_table(["項目", "數值"], rows, ["left", "right"]))


# ============================================================
# 4. 規則擷取與輸出
# ============================================================

def format_threshold(value):
    """門檻數字以一般格式顯示；大數字加千分位，避免科學記號。"""
    if abs(value) >= 1e4:
        return f"{value:,.0f}"
    return f"{value:.4g}"


def bounds_to_text(bounds):
    """將同一欄位的上下限合併成一條條件，例如 30 < age <= 50。"""
    parts = []
    for f, (low, high) in bounds.items():
        if low is not None and high is not None:
            parts.append(f"{format_threshold(low)} < {f} <= {format_threshold(high)}")
        elif low is not None:
            parts.append(f"{f} > {format_threshold(low)}")
        elif high is not None:
            parts.append(f"{f} <= {format_threshold(high)}")
    return parts


def extract_rules(model, feature_names, task_type, n_train):
    """
    走訪樹的每個葉節點，組合從根到葉的條件作為一條規則。
    同一欄位的多次切分會合併為單一區間（下限、上限），避免重複條件。
    """
    tree = model.tree_
    rules = []

    def walk(node, bounds):
        if tree.children_left[node] == -1:
            n = int(tree.n_node_samples[node])
            val = tree.value[node][0]
            if task_type == "classification":
                frac = val / val.sum()
                k = int(np.argmax(frac))
                outcome = f"{model.classes_[k]}（純度 {frac[k] * 100:.1f}%）"
            else:
                outcome = f"平均 {float(val[0]):.4f}"
            rules.append({
                "conds": bounds_to_text(bounds),
                "n": n,
                "coverage": n / n_train * 100,
                "outcome": outcome,
                "small": n < MIN_LEAF_SAMPLES,
            })
            return

        f = feature_names[tree.feature[node]]
        thr = float(tree.threshold[node])
        low, high = bounds.get(f, (None, None))

        left = dict(bounds)
        left[f] = (low, thr if high is None else min(high, thr))
        right = dict(bounds)
        right[f] = (thr if low is None else max(low, thr), high)

        walk(tree.children_left[node], left)
        walk(tree.children_right[node], right)

    walk(0, {})
    rules.sort(key=lambda r: -r["n"])
    return rules


def write_rules(rules, report):
    section(report, "【5. 決策規則（依樣本數由多到少）】")
    report.write(
        "說明：每條規則為從根節點到葉節點的條件組合，所有條件需同時成立。"
        "二元編碼欄位（如 gender_F）的條件 <= 0.5 代表「否」，> 0.5 代表「是」。"
    )
    for idx, rule in enumerate(rules, start=1):
        cond_text = " 且 ".join(rule["conds"]) if rule["conds"] else "（全部資料）"
        report.write(f"\n規則 {idx}：若 {cond_text}")
        report.write(f"  → 結果：{rule['outcome']}")
        note = "樣本不足，僅供參考" if rule["small"] else "樣本數足夠"
        report.write(
            f"  → 樣本數 {rule['n']:,}（占訓練資料 {rule['coverage']:.1f}%）｜{note}"
        )


def write_tree_text(model, feature_names, report):
    section(report, "【6. 完整樹狀結構（文字版）】")
    report.write(export_text(model, feature_names=list(feature_names), show_weights=False))


def write_importance(model, feature_names, original_cols, report):
    section(report, "【7. 變數重要性（最終模型）】")
    agg = {}
    for name, imp in zip(feature_names, model.feature_importances_):
        key = original_feature_name(name, original_cols)
        agg[key] = agg.get(key, 0.0) + float(imp)
    ordered = sorted(agg.items(), key=lambda kv: -kv[1])
    rows = [[k, f"{v:.4f}"] for k, v in ordered if v > 0]
    if rows:
        report.write(format_table(["原始欄位", "重要性"], rows, ["left", "right"]))
    else:
        report.write("提醒：最終模型未使用任何特徵分裂，樹只有一個節點，請檢查資料或深度設定。")
    report.write("說明：重要性為該欄位在分裂時減少不純度的累計比例，只代表模型使用程度，不代表因果。")


def plot_tree_structure(model, feature_names, task_type, chosen, output_dir, report):
    depth_show = min(chosen, PLOT_DISPLAY_DEPTH)
    width = max(14, min(30, model.get_n_leaves() * 1.2))
    fig, ax = plt.subplots(figsize=(width, 8))
    class_names = [str(c) for c in model.classes_] if task_type == "classification" else None
    plot_tree(
        model,
        feature_names=list(feature_names),
        class_names=class_names,
        filled=True,
        impurity=False,
        max_depth=depth_show,
        fontsize=8,
        ax=ax,
    )
    ax.set_title(f"Decision Tree Structure (top {depth_show} levels shown)")
    path = Path(output_dir) / TREE_PLOT_FILENAME
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    report.write(f"樹狀圖已輸出（顯示前 {depth_show} 層）：{path.resolve()}")


# ============================================================
# 5. 穩定性檢查（K 折）
# ============================================================

def stability_check(X, y, task_type, depth, report):
    if task_type == "classification":
        counts = y.value_counts(dropna=True)
        n_splits = min(CV_FOLDS, int(counts.min())) if not counts.empty else 0
        if n_splits < 2:
            report.write("穩定性檢查略過：每個類別至少需要 2 筆訓練資料。")
            return
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        split_iter = splitter.split(X, y)
    else:
        n_splits = min(CV_FOLDS, len(y))
        if n_splits < 2:
            report.write("穩定性檢查略過：至少需要 2 筆訓練資料。")
            return
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        split_iter = splitter.split(X)

    section(report, f"【8. 穩定性檢查（{n_splits} 折，深度 {depth}）】")

    fold_scores = []
    top_hits = {}
    importance_folds = []
    original_cols = list(X.columns)

    for tr_idx, te_idx in split_iter:
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]

        pre = build_preprocessor(X_tr)
        Xtr_t = pre.fit_transform(X_tr)
        Xte_t = pre.transform(X_te)
        names = list(pre.get_feature_names_out())

        model = make_tree(task_type, depth).fit(Xtr_t, y_tr)
        fold_scores.append(primary_value(model, Xte_t, y_te, task_type))

        # 前兩層分裂的特徵（根節點與其直接子節點）
        t = model.tree_
        fold_top = set()
        if t.children_left[0] != -1:
            fold_top.add(original_feature_name(names[t.feature[0]], original_cols))
            for child in (t.children_left[0], t.children_right[0]):
                if t.children_left[child] != -1:
                    fold_top.add(original_feature_name(names[t.feature[child]], original_cols))
        for f in fold_top:
            top_hits[f] = top_hits.get(f, 0) + 1

        fold_imp = {}
        for name, imp in zip(names, model.feature_importances_):
            key = original_feature_name(name, original_cols)
            fold_imp[key] = fold_imp.get(key, 0.0) + float(imp)
        importance_folds.append(fold_imp)

    all_keys = set()
    for fold_imp in importance_folds:
        all_keys |= set(fold_imp)
    importance_by_fold = {
        k: [fold_imp.get(k, 0.0) for fold_imp in importance_folds] for k in all_keys
    }

    name = primary_name(task_type)
    mean_score = float(np.mean(fold_scores))
    std_score = float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0
    report.write(f"各折測試 {name}：{', '.join(f'{s:.4f}' for s in fold_scores)}")
    report.write(f"平均 ± 標準差：{mean_score:.4f} ± {std_score:.4f}")

    rows = []
    for key in sorted(importance_by_fold, key=lambda k: -np.mean(importance_by_fold[k])):
        vals = importance_by_fold[key]
        std_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        rows.append([
            key,
            f"{top_hits.get(key, 0)}/{n_splits}",
            f"{np.mean(vals):.4f}",
            f"{std_val:.4f}",
        ])
    report.write("\n各欄位在各折的表現：")
    report.write(format_table(
        ["原始欄位", "出現在前兩層的折數", "平均重要性", "重要性標準差"],
        rows, ["left", "right", "right", "right"],
    ))
    report.write(
        f"判讀：前兩層出現的折數越接近 {n_splits}/{n_splits}，代表該分裂越穩定；"
        "只出現在少數折的規則，應視為偶發，不宜單獨作為結論。"
    )


def write_interpretation_notes(report):
    section(report, "【9. 解讀提醒】")
    notes = [
        ["1", "規則描述的是資料中的關聯，不代表因果，不可直接推論為「改變條件就會改變結果」。"],
        ["2", "單棵決策樹對資料變動敏感，請以第 8 節的穩定性結果判斷規則是否可信。"],
        ["3", "樣本數少的葉節點規則不穩定，應先確認樣本是否足夠再採取行動。"],
        ["4", "深度與容許範圍為經驗值，若結論需要精確數字，請搭配其他模型或領域知識驗證。"],
        ["5", "Leakage 欄位需由使用者確認；若排除不當，規則可能只是重述結果。"],
    ]
    report.write(format_table(["#", "說明"], notes, ["right", "left"]))


# ============================================================
# 6. 主流程
# ============================================================

def build_preset(state, columns, report):
    """依共用設定決定預設值：完整且使用者同意沿用 → 全部沿用；只有 Target → 只沿用 Target。"""
    saved = saved_setup(state, columns)
    if saved is None:
        return {}
    if "task_type" in saved and "id_cols" in saved:
        if ask_reuse_setup(saved):
            report.write(f"已沿用共用設定（來源：{saved.get('set_by')}）。")
            return saved
        return {}
    return {"target": saved["target"]}


def save_choices_to_setup(state, setup):
    """寫入共用設定（保留其他步驟已設定的欄位；Target 改變時清除舊設定）。"""
    old = state.get("setup") or {}
    keep = old if old.get("target") == setup["target"] else {}
    new = {**keep,
           "target": setup["target"],
           "task_type": setup["task_type"],
           "id_cols": list(setup.get("id_cols", [])),
           "leakage_cols": list(setup.get("leakage_cols", []))}
    save_setup(state, new, STEP_NAME)


def run_decision_tree(df, setup, output_dir, report, df_test=None):
    """
    Part 5 決策樹分析（不含問答）。setup 由呼叫端提供。
    - df_test 為 None：程式自行切分（獨立切分）。
    - df_test 有值：使用 Part_b 切好的測試檔，訓練檔為 df。
    回傳 dict：ok、task_type、depth。
    """
    task_type = setup["task_type"]
    if df_test is None:
        X, y = prepare_data(df, setup, report)
        if task_type == "classification":
            validate_stratified_split(y, TEST_SIZE, "訓練／測試切分")
        stratify = y if task_type == "classification" else None
        X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=stratify)
        report.write(f"切分方式：獨立切分（測試集比例 {TEST_SIZE:.0%}，分層隨機）。")
    else:
        X_tr_raw, y_tr = prepare_data(df, setup, report)
        X_te_raw, y_te = prepare_data(df_test, setup, report)
        X_te_raw = X_te_raw.reindex(columns=X_tr_raw.columns)
        report.write("切分方式：沿用 Part_b 的訓練檔與測試檔。")

    # 深度選擇：只在訓練集內切出驗證集比較，測試集不參與
    if task_type == "classification":
        validate_stratified_split(y_tr, VAL_SIZE, "訓練集內的深度驗證切分")
    X_fit_raw, X_val_raw, y_fit, y_val = train_test_split(
        X_tr_raw, y_tr, test_size=VAL_SIZE, random_state=RANDOM_STATE,
        stratify=y_tr if task_type == "classification" else None)
    pre_fit = build_preprocessor(X_fit_raw)
    X_fit = pre_fit.fit_transform(X_fit_raw)
    X_val = pre_fit.transform(X_val_raw)
    report.write(f"深度選擇：從訓練集內切出 {VAL_SIZE:.0%} 作為驗證集（訓練 {len(y_fit):,} 筆、"
                 f"驗證 {len(y_val):,} 筆）；測試集不參與深度選擇。")
    rows = depth_comparison(X_fit, y_fit, X_val, y_val, task_type)
    chosen, best, eligible = choose_depth(rows, task_type)
    write_depth_table(rows, task_type, chosen, report)
    plot_depth_curve(rows, task_type, output_dir, report)
    write_depth_decision(chosen, best, eligible, task_type, report)

    # 最終模型：用完整訓練集重新擬合，測試集只評估一次
    pre = build_preprocessor(X_tr_raw)
    X_tr = pre.fit_transform(X_tr_raw)
    X_te = pre.transform(X_te_raw)
    feature_names = list(pre.get_feature_names_out())
    original_cols = list(X_tr_raw.columns)

    final_model = make_tree(task_type, chosen).fit(X_tr, y_tr)
    write_final_metrics(final_model, X_tr, y_tr, X_te, y_te, task_type, chosen, report)

    rules = extract_rules(final_model, feature_names, task_type, len(y_tr))
    write_rules(rules, report)
    write_tree_text(final_model, feature_names, report)
    write_importance(final_model, feature_names, original_cols, report)
    plot_tree_structure(final_model, feature_names, task_type, chosen, output_dir, report)

    # 穩定性分析只使用訓練資料；保留測試集作為最後一次評估。
    stability_check(X_tr_raw, y_tr, task_type, chosen, report)
    write_interpretation_notes(report)
    return {"ok": True, "message": "", "task_type": task_type, "depth": chosen}


STANDARD_PARAMS_FILENAME = "standardization_params.json"  # Part_b 設定檔


def find_pairs(folder):
    """找出 Part_b 輸出的訓練／測試檔配對：{資料名: (train_path, test_path)}。"""
    pairs = {}
    for train_path in sorted(glob.glob(str(Path(folder) / "*_train_std.csv"))):
        stem = Path(train_path).name[: -len("_train_std.csv")]
        test_path = Path(folder) / f"{stem}_test_std.csv"
        if test_path.exists():
            pairs[stem] = (train_path, str(test_path))
    return pairs


def find_part_b_folder(state):
    """從流程狀態找出最近一次 Part_b 的輸出資料夾（outputs/<資料名>/part_b）。"""
    for entry in reversed(state.get("history", [])):
        if entry.get("step") == "part_b" and entry.get("output"):
            return Path(entry["output"]).parent
    return None


def read_part_b_choices(folder, report):
    """讀取 Part_b 的設定（切分方式、時間欄位等）；找不到時回傳空字典。"""
    path = Path(folder) / STANDARD_PARAMS_FILENAME
    if not path.exists():
        report.write("未找到 Part_b 設定檔。")
        return {}
    try:
        choices = json.loads(path.read_text(encoding="utf-8")).get("choices", {})
    except (json.JSONDecodeError, AttributeError) as error:
        report.write(f"Part_b 設定檔讀取失敗（{error}）。")
        return {}
    report.write(f"已讀取 Part_b 設定檔：{path.resolve()}")
    return choices


def main():
    state = load_state()
    gate = step_gate("Part 5 決策樹")
    if gate == "quit":
        print("已結束流程。")
        return
    if gate == "skip":
        print("已跳過 Part 5，輸入檔維持不變。")
        return

    folder = find_part_b_folder(state)
    pairs = find_pairs(folder) if (folder is not None and folder.exists()) else {}
    use_part_b = False
    if pairs:
        pick = ask_choice(
            "偵測到 Part_b 的切分結果，請選擇：",
            ["使用 Part_b 的訓練／測試檔（推薦，與 Part 3、Part 4 一致）",
             "不使用，直接選擇輸入檔（由本程式獨立切分）"])
        use_part_b = pick.startswith("使用")

    if use_part_b:
        output_dir = make_output_dir(folder.parent.name, STEP_NAME)
        input_path = None
    else:
        input_path = choose_input(state)
        output_dir = make_output_dir(dataset_stem(input_path), STEP_NAME)
    report_path = output_dir / REPORT_FILENAME
    report = ReportWriter(report_path)

    try:
        if use_part_b:
            if len(pairs) == 1:
                stem = next(iter(pairs))
            else:
                stem = ask_choice("請選擇 Part_b 輸出的資料：", list(pairs.keys()))
            train_path, test_path = pairs[stem]
            train_df = pd.read_csv(train_path, encoding="utf-8-sig")
            test_df = pd.read_csv(test_path, encoding="utf-8-sig")
            part_b_choices = read_part_b_choices(folder, report)
            input_label = f"{Path(train_path).name}（Part_b 切分）"
        else:
            report.write("正在載入資料……")
            df = load_data(input_path)
            if df.empty or df.shape[1] == 0:
                report.write("錯誤：資料為空或沒有欄位。")
                return
            train_df, test_df = df, None
            part_b_choices = {}
            train_path = input_path
            input_label = f"{Path(input_path).name}（程式獨立切分）"

        section(report, "Decision Tree（管理決策用）")
        report.write(format_table(
            ["項目", "內容"],
            [["輸入", input_label],
             ["資料筆數", f"{len(train_df):,}"],
             ["執行時間", datetime.now().strftime("%Y-%m-%d %H:%M:%S")]],
            ["left", "left"],
        ))

        preset = build_preset(state, list(train_df.columns), report)
        setup = interactive_setup(train_df, preset)
        if use_part_b and part_b_choices.get("split_method", "random") != "random":
            setup["time_col"] = part_b_choices.get("time_col")
        save_choices_to_setup(state, setup)

        result = run_decision_tree(train_df, setup, output_dir, report, df_test=test_df)
        if not result["ok"]:
            if result["message"]:
                report.write(result["message"])
            return

        report.write(f"\nTXT 報告已輸出：{report_path.resolve()}")
        record_step(state, STEP_NAME, report_path, note=f"輸入：{Path(train_path).name}")

    except Exception as error:
        report.write("\n程式執行時發生錯誤：")
        report.write(f"{type(error).__name__}: {error}")
        raise
    finally:
        report.close()


if __name__ == "__main__":
    main()
