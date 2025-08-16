"""MT5 Bridge & Simple Technical Strategy (Phase 2 integration scaffold).

This module provides:
- MT5Connector: safe wrapper around MetaTrader5 initialization & data fetch.
- IndicatorStrategy: simple MACD / RSI / SMA crossover style signal logic.
- OrderExecutor: thin abstraction to send / close orders (market only).
- BridgeLoop: orchestrator to periodically fetch latest bars, generate signals,
  and (optionally) submit trades (disabled by default for safety).

Usage examples:

Fetch and print a signal without trading:
    python -m src.strategies.mt5_bridge --symbol EURUSD --timeframe M5 --print-only

Run live loop with dry-run (no order placement) updating every 10s:
    python -m src.strategies.mt5_bridge --symbol XAUUSD --interval 10 --dry-run

Enable live trading (BE CAREFUL - demo recommended):
    python -m src.strategies.mt5_bridge --symbol EURUSD --enable-trading \
        --risk-volume 0.05 --timeframe M30

Environment prerequisites:
- Install MetaTrader5 in a Python version supported by the package (3.10/3.11).
- Terminal must have the symbol visible / market watch subscribed.

This file intentionally keeps strategy logic separated from the ML model loop.
Later we can merge ML predictions with technical signals for hybrid decisions.
"""
from __future__ import annotations
import argparse
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Tuple

import pandas as pd

try:
    import MetaTrader5 as mt5  # type: ignore
except ImportError:  # pragma: no cover - environment without MT5
    mt5 = None  # type: ignore

from finta import TA  # lightweight technical indicators

# Mapping human friendly timeframe codes to MT5 constants
TIMEFRAME_MAP = {
    'M1': 'TIMEFRAME_M1',
    'M5': 'TIMEFRAME_M5',
    'M15': 'TIMEFRAME_M15',
    'M30': 'TIMEFRAME_M30',
    'H1': 'TIMEFRAME_H1',
    'H4': 'TIMEFRAME_H4',
}

@dataclass
class StrategySignal:
    symbol: str
    timestamp: datetime
    sma_dir: str
    macd_dir: str
    rsi_dir: str
    last_close: float
    sma: float

    def consensus(self) -> str:
        votes = [self.sma_dir, self.macd_dir, self.rsi_dir]
        buys = votes.count('buy')
        sells = votes.count('sell')
        if buys > sells and buys >= 2:
            return 'buy'
        if sells > buys and sells >= 2:
            return 'sell'
        return 'flat'

class MT5Connector:
    def __init__(self):
        if mt5 is None:
            raise RuntimeError("MetaTrader5 package not available in this environment.")
        if not mt5.initialize():  # pragma: no cover (live env)
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")

    def fetch_rates(self, symbol: str, timeframe_code: str, count: int) -> pd.DataFrame:
        tf_const_name = TIMEFRAME_MAP.get(timeframe_code.upper())
        if tf_const_name is None:
            raise ValueError(f"Unsupported timeframe '{timeframe_code}'. Choices: {list(TIMEFRAME_MAP)}")
        tf_const = getattr(mt5, tf_const_name)
        rates = mt5.copy_rates_from_pos(symbol, tf_const, 0, count)
        if rates is None:
            raise RuntimeError(f"Failed to copy rates: {mt5.last_error()}")
        df = pd.DataFrame(rates)
        if df.empty:
            raise RuntimeError("No rate data returned.")
        df.rename(columns={'tick_volume':'volume'}, inplace=True)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        return df

class IndicatorStrategy:
    def __init__(self, sma_period: int = 100):
        self.sma_period = sma_period

    def compute(self, df: pd.DataFrame) -> StrategySignal:
        work = df.tail(self.sma_period).copy()
        last_close = work.iloc[-1].close
        sma = work.close.mean()
        # Ensure required columns for finta
        ohlc = pd.DataFrame({
            'open': work['open'],
            'high': work['high'],
            'low': work['low'],
            'close': work['close'],
            'volume': work['volume'],
        })
        macd_df = TA.MACD(ohlc).tail(2)
        rsi_val = TA.RSI(ohlc).tail(1).iloc[-1]
        macd_dir = 'buy' if macd_df.iloc[-1].MACD > macd_df.iloc[-1].SIGNAL else 'sell'
        sma_dir = 'buy' if last_close > sma else 'sell'
        # RSI logic typical thresholds 30/70; adapt from provided script (35/65 inverted)
        if rsi_val > 65:
            rsi_dir = 'sell'
        elif rsi_val < 35:
            rsi_dir = 'buy'
        else:
            rsi_dir = 'flat'
        return StrategySignal(
            symbol='UNKNOWN',  # filled later
            timestamp=pd.Timestamp.utcnow().to_pydatetime(),
            sma_dir=sma_dir,
            macd_dir=macd_dir,
            rsi_dir=rsi_dir,
            last_close=float(last_close),
            sma=float(sma),
        )

class OrderExecutor:
    def __init__(self, deviation: int = 20, magic: int = 100):
        self.deviation = deviation
        self.magic = magic

    def market_order(self, symbol: str, volume: float, side: str):  # pragma: no cover (requires MT5)
        tick = mt5.symbol_info_tick(symbol)
        order_map = {'buy': mt5.ORDER_TYPE_BUY, 'sell': mt5.ORDER_TYPE_SELL}
        price = tick.ask if side == 'buy' else tick.bid
        request = {
            'action': mt5.TRADE_ACTION_DEAL,
            'symbol': symbol,
            'volume': volume,
            'type': order_map[side],
            'price': price,
            'deviation': self.deviation,
            'magic': self.magic,
            'comment': 'py bridge order',
            'type_time': mt5.ORDER_TIME_GTC,
            'type_filling': mt5.ORDER_FILLING_IOC,
        }
        return mt5.order_send(request)

    def close_symbol_positions(self, symbol: str):  # pragma: no cover
        positions = mt5.positions_get(symbol=symbol) or []
        for pos in positions:
            tick = mt5.symbol_info_tick(symbol)
            close_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.POSITION_TYPE_BUY else mt5.ORDER_TYPE_BUY
            price = tick.bid if close_type == mt5.ORDER_TYPE_SELL else tick.ask
            req = {
                'action': mt5.TRADE_ACTION_DEAL,
                'position': pos.ticket,
                'symbol': symbol,
                'volume': pos.volume,
                'type': close_type,
                'price': price,
                'deviation': self.deviation,
                'magic': self.magic,
                'comment': 'py bridge close',
                'type_time': mt5.ORDER_TIME_GTC,
                'type_filling': mt5.ORDER_FILLING_IOC,
            }
            mt5.order_send(req)

class BridgeLoop:
    def __init__(self, symbol: str, timeframe: str, interval: int, sma_period: int, risk_volume: float,
                 enable_trading: bool, print_only: bool):
        self.symbol = symbol
        self.timeframe = timeframe
        self.interval = interval
        self.sma_period = sma_period
        self.risk_volume = risk_volume
        self.enable_trading = enable_trading
        self.print_only = print_only
        self.strategy = IndicatorStrategy(sma_period=sma_period)
        self.executor = OrderExecutor()
        self.mt5c = MT5Connector()

    def loop(self):  # pragma: no cover (live loop)
        print(f"Starting MT5 bridge loop for {self.symbol} TF={self.timeframe} interval={self.interval}s")
        while True:
            try:
                df = self.mt5c.fetch_rates(self.symbol, self.timeframe, self.sma_period + 5)
                signal = self.strategy.compute(df)
                signal.symbol = self.symbol
                decision = signal.consensus()
                print(f"[{datetime.utcnow().isoformat()}] {self.symbol} close={signal.last_close:.5f} "
                      f"SMA={signal.sma:.5f} MACD={signal.macd_dir} RSI={signal.rsi_dir} SMA_DIR={signal.sma_dir} -> CONSENSUS={decision}")
                if self.enable_trading and not self.print_only and decision in ('buy','sell'):
                    # Simple reversal: close opposite then open new
                    self.executor.close_symbol_positions(self.symbol)
                    self.executor.market_order(self.symbol, self.risk_volume, decision)
            except Exception as e:
                print('Error in loop:', e)
            time.sleep(self.interval)

def parse_args():
    p = argparse.ArgumentParser(description='MT5 Bridge & SMA/MACD/RSI Strategy')
    p.add_argument('--symbol', default='EURUSD')
    p.add_argument('--timeframe', default='M30', choices=list(TIMEFRAME_MAP))
    p.add_argument('--interval', type=int, default=10, help='Seconds between polls')
    p.add_argument('--sma-period', type=int, default=100)
    p.add_argument('--risk-volume', type=float, default=0.05)
    p.add_argument('--enable-trading', action='store_true', help='Actually place trades (CAUTION)')
    p.add_argument('--print-only', action='store_true', help='Suppress any trading logic')
    return p.parse_args()


def main():  # pragma: no cover
    args = parse_args()
    if mt5 is None:
        print('MetaTrader5 package not installed. Install in supported Python (e.g., 3.10) to run bridge.')
        return
    loop = BridgeLoop(symbol=args.symbol, timeframe=args.timeframe, interval=args.interval,
                      sma_period=args.sma_period, risk_volume=args.risk_volume,
                      enable_trading=args.enable_trading, print_only=args.print_only)
    loop.loop()

if __name__ == '__main__':  # pragma: no cover
    main()
