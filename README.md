# 人性化資料分析工具

以 Python 建立的資料分析與機器學習準備工具，提供 Streamlit 網頁介面及命令列流程。設計重點是讓使用者逐步檢視資料、決定清理方式、準備特徵，再比較模型並保存分析成果。

## 功能流程

1. 資料品質診斷與逐步資料清洗。
2. ML 準備度檢查。
3. 訓練／測試切分、數值轉換、縮放與類別欄位處理。
4. 分類、迴歸模型比較；Part 3 另支援分群。
5. 分類／迴歸模型訓練、評估與模型保存。
6. Part 5 決策樹分析、Part 6 新資料預測、歷史報告瀏覽與資料／成果管理。

網頁資料輸入支援 CSV、XLSX、XLS、JSON、Parquet。請依欄位意義判讀分析提示；統計關聯不代表因果，測試集應只用於最後評估。

## 資料洩漏防護

- 切分方式支援隨機（分層）、依群組（同一群組不跨訓練／測試，適合同一個體多次紀錄）、依時間（比例／截止點，不切斷同一時間點）。
- Part_a 清洗採「計畫重播」：清洗決策可看全資料，但填補值與離群界線於切分後只用訓練集估計，測試集僅套用。
- 過採樣複製品以原始列編號（`_orig_id`）標記，Part 4 交叉驗證自動改用 GroupKFold，同一筆複製品不跨 fold。
- 轉換、縮放與編碼參數只用訓練集計算；測試集只用於最後評估，不參與模型與參數選擇。
- 啟動腳本綁定 127.0.0.1，工具只接受本機連線。

## 系統需求

- Python 3.12（依賴鎖定以 Python 3.12.10 環境建立）
- Windows 或 macOS 啟動腳本

## 安裝

Windows：

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## 啟動

- Windows：雙擊 `start_analysis.bat`
- macOS：首次使用先執行 `chmod +x start_analysis.command`，之後雙擊該檔
- 手動啟動：`.venv` 中執行 `python -m streamlit run app.py`

XGBoost／LightGBM 為可選模型，可另外安裝 `requirements-optional-models.txt`。macOS 使用 LightGBM 前須安裝 OpenMP：`brew install libomp`。

## 專案結構

- `app.py`：Streamlit 網頁介面、頁面狀態、上傳與成果瀏覽。
- `core.py`：網頁呼叫的分析與預測包裝層。
- `common.py`：命令列共用資料讀取、互動流程與報告工具。
- `part_*.py`、`part_a.py`、`part_b.py`：診斷、清洗、前處理、模型比較及訓練流程。
- `model_preprocessing.py`：模型輸入前處理 Pipeline。
- `model_params_*.py`、`model_config.json`：模型參數定義與預設設定。
- `操作說明.md`：繁體中文操作手冊。
- `給程式生成AI的專案重建規格.md`：系統需求與重建規格。

## 資料與版本控制

原始資料、輸出報告、訓練模型、執行狀態與舊程式都留在本機，已加入 `.gitignore`，不會進入預設 Git 提交。請勿將含個人或機密資料的檔案解除忽略後公開。

## 驗證狀態

目前依賴版本取自檢視到的 Python 3.12.10 環境；Windows 與可選模型環境尚未完成實際安裝驗證。
