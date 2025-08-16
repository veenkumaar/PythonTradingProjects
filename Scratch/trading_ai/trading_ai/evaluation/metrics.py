from __future__ import annotations
import pandas as pd
import numpy as np


def performance_metrics(bt: pd.DataFrame) -> dict:
    ret = bt["strategy_ret"].fillna(0)
    ann_factor = 252  # daily
    cum_return = (1 + ret).prod() - 1
    ann_return = (1 + cum_return) ** (ann_factor / len(ret)) - 1 if len(ret) > 0 else 0
    ann_vol = ret.std() * (ann_factor ** 0.5)
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0
    max_dd = (bt["cum_equity"].cummax() - bt["cum_equity"]).max() / bt["cum_equity"].cummax().max()
    return {
        "cum_return": cum_return,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
    }
