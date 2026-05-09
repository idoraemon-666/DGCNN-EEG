from __future__ import annotations


def sn_cache_name(window_sec: float, stride_sec: float) -> str:
    ws = str(window_sec).replace(".", "p")
    ss = str(stride_sec).replace(".", "p")
    return f"de_w{ws}_s{ss}_sn_input_zscore"
