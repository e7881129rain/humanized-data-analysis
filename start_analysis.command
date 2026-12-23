#!/bin/bash
# 資料分析工具啟動檔（macOS）：雙擊執行。第一次使用前請在終端機執行一次：chmod +x start_analysis.command
cd "$(dirname "$0")" || exit 1

if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
elif [ -x "pdf-env/bin/python" ]; then
  PY="pdf-env/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="python3"
else
  echo "找不到 python3，請先安裝 Python。"
  read -r -p "按 Enter 關閉..."
  exit 1
fi

if ! "$PY" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)'; then
  echo "目前依賴鎖定 Python 3.12；請使用 Python 3.12 建立 .venv 後重新安裝 requirements.txt。"
  read -r -p "按 Enter 關閉..."
  exit 1
fi

# 不要終止 8501 上的任意程序；該連接埠可能屬於其他應用程式。
if command -v lsof >/dev/null 2>&1 && lsof -nP -iTCP:8501 -sTCP:LISTEN -t >/dev/null 2>&1; then
  echo "連接埠 8501 已被其他程序使用。請先確認並關閉該程序，再重新啟動本工具。"
  read -r -p "按 Enter 關閉..."
  exit 1
fi

# 5 秒後開啟瀏覽器
( sleep 5 && open "http://localhost:8501" ) &

echo "啟動中。要停止程式，直接關閉此視窗或按 Ctrl+C。"
"$PY" -m streamlit run app.py --server.headless true --server.address 127.0.0.1
