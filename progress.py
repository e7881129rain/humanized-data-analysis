"""
背景任務進度回報。長時間的迴圈每跑完一步呼叫 step()，Streamlit 端用 snapshot() 讀取。
Streamlit 可將每個工作階段的狀態綁定到背景執行緒；未綁定時仍使用模組預設狀態。
"""
import threading
import time

_LOCK = threading.Lock()
_LOCAL = threading.local()
_STATE = {"done": 0, "total": 0, "message": "準備中", "last": time.time()}


def bind(state):
    """讓目前背景執行緒的進度寫入指定任務狀態。"""
    _LOCAL.state = state


def unbind():
    """解除目前背景執行緒的任務進度綁定。"""
    if hasattr(_LOCAL, "state"):
        del _LOCAL.state


def _target_state():
    return getattr(_LOCAL, "state", _STATE)


def start(total):
    """開始新任務：設定總步數並清空進度。"""
    with _LOCK:
        _target_state().update(done=0, total=total, message="準備中", last=time.time())


def step(message):
    """完成一步（或即將開始一步）時呼叫；message 會顯示在畫面上。"""
    with _LOCK:
        state = _target_state()
        state["done"] += 1
        state["message"] = message
        state["last"] = time.time()


def snapshot(state=None):
    with _LOCK:
        return dict(state if state is not None else _target_state())
