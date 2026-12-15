"""Simulador barra-a-barra estrictamente causal (Open t+1, 100% Taker, funding 1h/8h)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import polars as pl

from thermos.risk.sizing import RiskSizingConfig, compute_position_size
from thermos.signals.candidates import (
    M1TrendParams,
    S1v2PanicParams,
    evaluate_m1_long,
    evaluate_m1_short,
    evaluate_s1v2_panic_long,
)
from thermos.signals.engine_s1 import (
    S1LongParams,
    S1ShortParams,
    S2AblationParams,
    SignalDecision,
    evaluate_s1_long,
    evaluate_s1_short,
)
from thermos.signals.gates import GateSnapshot

TradeMode = Literal["LONG_ONLY", "SHORT_ONLY", "BOTH"]


@dataclass(frozen=True)
class SimulatedTrade:
    symbol: str
    direction: int
    signal_bar_idx: int
    entry_ts_ms: int
    exit_ts_ms: int
    entry_price: float
    exit_price: float
    notional_usd: float
    gross_return: float
    cost_return: float
    funding_return: float
    net_pnl_usd: float
    net_return_on_equity: float
    exit_reason: str


@dataclass(frozen=True)
class BacktestResult:
    mode: TradeMode
    initial_equity_usd: float
    final_equity_usd: float
    total_trades: int
    win_rate: float
    profit_factor: float
    sharpe_annualized: float
    max_drawdown_pct: float
    bar_returns: np.ndarray
    trades: list[SimulatedTrade]


def run_causal_backtest(
    df: pl.DataFrame,
    mode: TradeMode = "LONG_ONLY",
    sz_decimals: int = 4,
    initial_equity_usd: float = 50.0,
    round_trip_cost_bps: float = 20.0,
    signal_delay_bars: int = 0,
    s1_long_params: S1LongParams | None = None,
    s1_short_params: S1ShortParams | None = None,
    s2_params: S2AblationParams | None = None,
    sizing_cfg: RiskSizingConfig | None = None,
) -> BacktestResult:
    """Simula ejecución estrictamente en Open(t+1+delay) con fricción Taker y funding horario/8h.

    - Ajuste 4: Permite auditar `LONG_ONLY` y `SHORT_ONLY` por separado.
    - Modela explícitamente `funding_interval_hours` (1 en Hyperliquid 2024–2026; 8 en Binance CEX).
    """
    ordered = df.sort("close_ts_ms")
    n = ordered.height
    if n < 3:
        return BacktestResult(mode, initial_equity_usd, initial_equity_usd, 0, 0.0, 0.0, 0.0, 0.0, np.zeros(n), [])

    opens = ordered["open"].to_numpy()
    highs = ordered["high"].to_numpy()
    lows = ordered["low"].to_numpy()
    closes = ordered["close"].to_numpy()
    ts_arr = ordered["close_ts_ms"].to_numpy()
    open_ts_arr = ordered["open_ts_ms"].to_numpy() if "open_ts_ms" in ordered.columns else ts_arr

    z_oi = ordered["z_delta_oi"].to_numpy()
    z_fund = ordered["z_funding"].to_numpy()
    z_taker = ordered["z_taker_ratio"].to_numpy()
    abs_long = ordered["absorption_long_ok"].to_numpy()
    abs_short = ordered["absorption_short_ok"].to_numpy()
    atr_pct_arr = (ordered["atr"] / ordered["close"]).fill_null(0.02).to_numpy()
    dvol_high = ordered["dvol_high_regime"].to_numpy()
    range_atr = ordered["range_atr_ratio"].to_numpy()

    funding_rate = ordered["funding_rate"].fill_null(0.0).to_numpy()
    funding_iv = (
        ordered["funding_interval_hours"].fill_null(8).to_numpy()
        if "funding_interval_hours" in ordered.columns
        else np.full(n, 8, dtype=np.int64)
    )
    funding_event_mask = (
        ordered["is_funding_settlement"].fill_null(False).to_numpy()
        if "is_funding_settlement" in ordered.columns
        else np.ones(n, dtype=bool)
    )

    macro_blackout = (
        ordered["is_macro_blackout"].fill_null(False).to_numpy()
        if "is_macro_blackout" in ordered.columns
        else np.zeros(n, dtype=bool)
    )
    basis_bps = (
        ordered["hl_binance_basis_bps"].fill_null(0.0).to_numpy()
        if "hl_binance_basis_bps" in ordered.columns
        else np.zeros(n, dtype=np.float64)
    )
    usdc_peg = (
        ordered["usdc_usdt_price"].fill_null(1.0).to_numpy()
        if "usdc_usdt_price" in ordered.columns
        else np.ones(n, dtype=np.float64)
    )
    z_att = ordered["z_attention"].fill_null(0.0).to_numpy() if "z_attention" in ordered.columns else np.zeros(n)
    z_sent = ordered["z_sentiment_ortho"].fill_null(0.0).to_numpy() if "z_sentiment_ortho" in ordered.columns else np.zeros(n)
    symbol = str(ordered["symbol"][0])

    s_cfg = sizing_cfg or RiskSizingConfig(min_equity_floor_usd=0.0)
    equity = initial_equity_usd
    peak_equity = initial_equity_usd
    max_dd = 0.0
    bar_returns = np.zeros(n, dtype=np.float64)
    trades: list[SimulatedTrade] = []

    half_cost = (round_trip_cost_bps / 2.0) / 10_000.0
    i = 0
    while i < n - 1 - signal_delay_bars:
        sig_idx = i
        gates = GateSnapshot(
            is_macro_blackout=bool(macro_blackout[sig_idx]),
            hl_binance_basis_bps=float(basis_bps[sig_idx]),
            usdc_usdt_price=float(usdc_peg[sig_idx]),
            range_atr_ratio=float(range_atr[sig_idx]),
        )

        decision: SignalDecision | None = None
        if mode in ("LONG_ONLY", "BOTH"):
            d_long = evaluate_s1_long(
                z_delta_oi=float(z_oi[sig_idx]),
                z_funding=float(z_fund[sig_idx]),
                z_taker_ratio=float(z_taker[sig_idx]),
                absorption_long_ok=bool(abs_long[sig_idx]),
                atr_pct=float(atr_pct_arr[sig_idx]),
                dvol_high_regime=bool(dvol_high[sig_idx]),
                gates=gates,
                params=s1_long_params,
                s2=s2_params,
                z_attention=float(z_att[sig_idx]),
                z_sentiment_ortho=float(z_sent[sig_idx]),
                round_trip_cost_bps=round_trip_cost_bps,
            )
            if d_long.direction == 1:
                decision = d_long

        if decision is None and mode in ("SHORT_ONLY", "BOTH"):
            d_short = evaluate_s1_short(
                z_delta_oi=float(z_oi[sig_idx]),
                z_funding=float(z_fund[sig_idx]),
                z_taker_ratio=float(z_taker[sig_idx]),
                absorption_short_ok=bool(abs_short[sig_idx]),
                atr_pct=float(atr_pct_arr[sig_idx]),
                dvol_high_regime=bool(dvol_high[sig_idx]),
                gates=gates,
                params=s1_short_params,
                s2=s2_params,
                z_attention=float(z_att[sig_idx]),
                z_sentiment_ortho=float(z_sent[sig_idx]),
                round_trip_cost_bps=round_trip_cost_bps,
            )
            if d_short.direction == -1:
                decision = d_short

        if decision is None or decision.direction == 0:
            i += 1
            continue

        entry_idx = sig_idx + 1 + signal_delay_bars
        if entry_idx >= n:
            break
        entry_px = float(opens[entry_idx])
        sizing = compute_position_size(
            equity_usd=equity,
            mark_price=entry_px,
            stop_loss_pct=decision.stop_loss_pct,
            sz_decimals=sz_decimals,
            dvol_high_regime=decision.dvol_high_regime,
            cfg=s_cfg,
        )
        if not sizing.approved:
            i += 1
            continue

        sl_px = (
            entry_px * (1.0 - decision.stop_loss_pct)
            if decision.direction == 1
            else entry_px * (1.0 + decision.stop_loss_pct)
        )
        tp_px = (
            entry_px * (1.0 + decision.take_profit_pct)
            if decision.direction == 1
            else entry_px * (1.0 - decision.take_profit_pct)
        )

        max_exit_idx = min(n - 1, entry_idx + decision.holding_max_hours - 1)
        exit_idx = max_exit_idx
        exit_px = float(closes[max_exit_idx])
        exit_reason = "TIME_STOP"
        cum_funding_ret = 0.0

        for j in range(entry_idx, max_exit_idx + 1):
            # Funding horario (1h en Hyperliquid) o 8h (Binance) si la barra liquida funding
            if funding_iv[j] == 1 or funding_event_mask[j]:
                cum_funding_ret += -decision.direction * float(funding_rate[j])

            if decision.direction == 1:
                if lows[j] <= sl_px:
                    exit_idx = j
                    exit_px = sl_px
                    exit_reason = "STOP_LOSS"
                    break
                if highs[j] >= tp_px:
                    exit_idx = j
                    exit_px = tp_px
                    exit_reason = "TAKE_PROFIT"
                    break
            else:
                if highs[j] >= sl_px:
                    exit_idx = j
                    exit_px = sl_px
                    exit_reason = "STOP_LOSS"
                    break
                if lows[j] <= tp_px:
                    exit_idx = j
                    exit_px = tp_px
                    exit_reason = "TAKE_PROFIT"
                    break

        gross_ret = decision.direction * (exit_px - entry_px) / entry_px
        cost_ret = 2.0 * half_cost
        net_ret_notional = gross_ret - cost_ret + cum_funding_ret
        net_pnl = sizing.notional_usd * net_ret_notional
        eq_ret = net_pnl / equity if equity > 0 else 0.0

        equity += net_pnl
        peak_equity = max(peak_equity, equity)
        if peak_equity > 0:
            max_dd = max(max_dd, (peak_equity - equity) / peak_equity)
        bar_returns[exit_idx] += eq_ret

        trades.append(
            SimulatedTrade(
                symbol=symbol,
                direction=decision.direction,
                signal_bar_idx=sig_idx,
                entry_ts_ms=int(open_ts_arr[entry_idx]),
                exit_ts_ms=int(ts_arr[exit_idx]),
                entry_price=entry_px,
                exit_price=exit_px,
                notional_usd=sizing.notional_usd,
                gross_return=gross_ret,
                cost_return=cost_ret,
                funding_return=cum_funding_ret,
                net_pnl_usd=net_pnl,
                net_return_on_equity=eq_ret,
                exit_reason=exit_reason,
            )
        )
        i = exit_idx + 1

    wins = [t.net_pnl_usd for t in trades if t.net_pnl_usd > 0]
    losses = [abs(t.net_pnl_usd) for t in trades if t.net_pnl_usd < 0]
    win_rate = len(wins) / len(trades) if trades else 0.0
    pf = (sum(wins) / sum(losses)) if losses else (float("inf") if wins else 0.0)
    std = float(np.std(bar_returns, ddof=1)) if len(bar_returns) > 1 else 0.0
    sharpe = (float(np.mean(bar_returns)) / std) * np.sqrt(8760.0) if std > 1e-12 else 0.0

    return BacktestResult(
        mode=mode,
        initial_equity_usd=initial_equity_usd,
        final_equity_usd=equity,
        total_trades=len(trades),
        win_rate=win_rate,
        profit_factor=pf,
        sharpe_annualized=sharpe,
        max_drawdown_pct=max_dd,
        bar_returns=bar_returns,
        trades=trades,
    )


def run_candidate_backtest(
    df: pl.DataFrame,
    strategy: Literal["M1", "S1V2"] = "M1",
    mode: TradeMode = "LONG_ONLY",
    sz_decimals: int = 4,
    initial_equity_usd: float = 50.0,
    round_trip_cost_bps: float = 20.0,
    signal_delay_bars: int = 0,
    use_trailing_stop: bool = True,
    m1_params: M1TrendParams | None = None,
    s1v2_params: S1v2PanicParams | None = None,
    sizing_cfg: RiskSizingConfig | None = None,
) -> BacktestResult:
    """Simulador causal (Open t+1, SL-first pesimista, Trailing Stop causal, funding 1h/8h)."""
    ordered = df.sort("close_ts_ms")
    n = ordered.height
    if n < 3:
        return BacktestResult(mode, initial_equity_usd, initial_equity_usd, 0, 0.0, 0.0, 0.0, 0.0, np.zeros(n), [])

    opens = ordered["open"].to_numpy()
    highs = ordered["high"].to_numpy()
    lows = ordered["low"].to_numpy()
    closes = ordered["close"].to_numpy()
    ts_arr = ordered["close_ts_ms"].to_numpy()
    open_ts_arr = ordered["open_ts_ms"].to_numpy() if "open_ts_ms" in ordered.columns else ts_arr

    z_oi = ordered["z_delta_oi"].to_numpy()
    z_fund = ordered["z_funding"].to_numpy()
    z_taker = ordered["z_taker_ratio"].to_numpy()
    mom_168h = ordered["mom_168h"].fill_null(0.0).to_numpy() if "mom_168h" in ordered.columns else np.zeros(n)
    abs_long = ordered["absorption_long_ok"].to_numpy()
    atr_pct_arr = (ordered["atr"] / ordered["close"]).fill_null(0.01).to_numpy()
    dvol_close = ordered["dvol_close"].fill_null(50.0).to_numpy() if "dvol_close" in ordered.columns else np.full(n, 50.0)
    dvol_high = ordered["dvol_high_regime"].to_numpy()
    range_atr = ordered["range_atr_ratio"].to_numpy()

    funding_rate = ordered["funding_rate"].fill_null(0.0).to_numpy()
    funding_iv = (
        ordered["funding_interval_hours"].fill_null(8).to_numpy()
        if "funding_interval_hours" in ordered.columns
        else np.full(n, 8, dtype=np.int64)
    )
    funding_event_mask = (
        ordered["is_funding_settlement"].fill_null(False).to_numpy()
        if "is_funding_settlement" in ordered.columns
        else np.ones(n, dtype=bool)
    )
    macro_blackout = ordered["is_macro_blackout"].fill_null(False).to_numpy() if "is_macro_blackout" in ordered.columns else np.zeros(n, dtype=bool)
    basis_bps = ordered["hl_binance_basis_bps"].fill_null(0.0).to_numpy() if "hl_binance_basis_bps" in ordered.columns else np.zeros(n)
    usdc_peg = ordered["usdc_usdt_price"].fill_null(1.0).to_numpy() if "usdc_usdt_price" in ordered.columns else np.ones(n)
    symbol = str(ordered["symbol"][0])

    s_cfg = sizing_cfg or RiskSizingConfig(min_equity_floor_usd=0.0)
    equity = initial_equity_usd
    peak_equity = initial_equity_usd
    max_dd = 0.0
    bar_returns = np.zeros(n, dtype=np.float64)
    trades: list[SimulatedTrade] = []
    half_cost = (round_trip_cost_bps / 2.0) / 10_000.0

    i = 0
    while i < n - 1 - signal_delay_bars:
        sig_idx = i
        gates = GateSnapshot(
            is_macro_blackout=bool(macro_blackout[sig_idx]),
            hl_binance_basis_bps=float(basis_bps[sig_idx]),
            usdc_usdt_price=float(usdc_peg[sig_idx]),
            range_atr_ratio=float(range_atr[sig_idx]),
        )

        decision: SignalDecision | None = None
        if strategy == "M1":
            if mode in ("LONG_ONLY", "BOTH"):
                d_l = evaluate_m1_long(
                    mom_168h=float(mom_168h[sig_idx]),
                    z_funding=float(z_fund[sig_idx]),
                    z_taker_ratio=float(z_taker[sig_idx]),
                    atr_pct_1h=float(atr_pct_arr[sig_idx]),
                    dvol_high_regime=bool(dvol_high[sig_idx]),
                    gates=gates,
                    params=m1_params,
                    round_trip_cost_bps=round_trip_cost_bps,
                )
                if d_l.direction == 1:
                    decision = d_l
            if decision is None and mode in ("SHORT_ONLY", "BOTH"):
                d_s = evaluate_m1_short(
                    mom_168h=float(mom_168h[sig_idx]),
                    z_funding=float(z_fund[sig_idx]),
                    z_taker_ratio=float(z_taker[sig_idx]),
                    atr_pct_1h=float(atr_pct_arr[sig_idx]),
                    dvol_high_regime=bool(dvol_high[sig_idx]),
                    gates=gates,
                    params=m1_params,
                    round_trip_cost_bps=round_trip_cost_bps,
                )
                if d_s.direction == -1:
                    decision = d_s
        elif strategy == "S1V2" and mode in ("LONG_ONLY", "BOTH"):
            d_p = evaluate_s1v2_panic_long(
                z_delta_oi=float(z_oi[sig_idx]),
                z_taker_ratio=float(z_taker[sig_idx]),
                dvol_close=float(dvol_close[sig_idx]),
                absorption_long_ok=bool(abs_long[sig_idx]),
                atr_pct_1h=float(atr_pct_arr[sig_idx]),
                dvol_high_regime=bool(dvol_high[sig_idx]),
                gates=gates,
                params=s1v2_params,
                round_trip_cost_bps=round_trip_cost_bps,
            )
            if d_p.direction == 1:
                decision = d_p

        if decision is None or decision.direction == 0:
            i += 1
            continue

        entry_idx = sig_idx + 1 + signal_delay_bars
        if entry_idx >= n:
            break
        entry_px = float(opens[entry_idx])
        sizing = compute_position_size(
            equity_usd=equity,
            mark_price=entry_px,
            stop_loss_pct=decision.stop_loss_pct,
            sz_decimals=sz_decimals,
            dvol_high_regime=decision.dvol_high_regime,
            cfg=s_cfg,
        )
        if not sizing.approved:
            i += 1
            continue

        sl_px = entry_px * (1.0 - decision.stop_loss_pct) if decision.direction == 1 else entry_px * (1.0 + decision.stop_loss_pct)
        tp_px = entry_px * (1.0 + decision.take_profit_pct) if decision.direction == 1 else entry_px * (1.0 - decision.take_profit_pct)
        max_exit_idx = min(n - 1, entry_idx + decision.holding_max_hours - 1)
        exit_idx = max_exit_idx
        exit_px = float(closes[max_exit_idx])
        exit_reason = "TIME_STOP"
        cum_funding_ret = 0.0

        for j in range(entry_idx, max_exit_idx + 1):
            if funding_iv[j] == 1 or funding_event_mask[j]:
                cum_funding_ret += -decision.direction * float(funding_rate[j])

            # SL-first pesimista en cada barra
            if decision.direction == 1:
                if lows[j] <= sl_px:
                    exit_idx, exit_px, exit_reason = j, sl_px, "STOP_LOSS"
                    break
                if highs[j] >= tp_px:
                    exit_idx, exit_px, exit_reason = j, tp_px, "TAKE_PROFIT"
                    break
                if use_trailing_stop:
                    sl_px = max(sl_px, float(closes[j]) * (1.0 - decision.stop_loss_pct))
            else:
                if highs[j] >= sl_px:
                    exit_idx, exit_px, exit_reason = j, sl_px, "STOP_LOSS"
                    break
                if lows[j] <= tp_px:
                    exit_idx, exit_px, exit_reason = j, tp_px, "TAKE_PROFIT"
                    break
                if use_trailing_stop:
                    sl_px = min(sl_px, float(closes[j]) * (1.0 + decision.stop_loss_pct))

        gross_ret = decision.direction * (exit_px - entry_px) / entry_px
        cost_ret = 2.0 * half_cost
        net_pnl = sizing.notional_usd * (gross_ret - cost_ret + cum_funding_ret)
        eq_ret = net_pnl / equity if equity > 0 else 0.0
        equity += net_pnl
        peak_equity = max(peak_equity, equity)
        if peak_equity > 0:
            max_dd = max(max_dd, (peak_equity - equity) / peak_equity)
        bar_returns[exit_idx] += eq_ret

        trades.append(
            SimulatedTrade(
                symbol=symbol,
                direction=decision.direction,
                signal_bar_idx=sig_idx,
                entry_ts_ms=int(open_ts_arr[entry_idx]),
                exit_ts_ms=int(ts_arr[exit_idx]),
                entry_price=entry_px,
                exit_price=exit_px,
                notional_usd=sizing.notional_usd,
                gross_return=gross_ret,
                cost_return=cost_ret,
                funding_return=cum_funding_ret,
                net_pnl_usd=net_pnl,
                net_return_on_equity=eq_ret,
                exit_reason=exit_reason,
            )
        )
        i = exit_idx + 1

    wins = [t.net_pnl_usd for t in trades if t.net_pnl_usd > 0]
    losses = [abs(t.net_pnl_usd) for t in trades if t.net_pnl_usd < 0]
    win_rate = len(wins) / len(trades) if trades else 0.0
    pf = (sum(wins) / sum(losses)) if losses else (float("inf") if wins else 0.0)
    std = float(np.std(bar_returns, ddof=1)) if len(bar_returns) > 1 else 0.0
    sharpe = (float(np.mean(bar_returns)) / std) * np.sqrt(8760.0) if std > 1e-12 else 0.0
    return BacktestResult(
        mode=mode,
        initial_equity_usd=initial_equity_usd,
        final_equity_usd=equity,
        total_trades=len(trades),
        win_rate=win_rate,
        profit_factor=pf,
        sharpe_annualized=sharpe,
        max_drawdown_pct=max_dd,
        bar_returns=bar_returns,
        trades=trades,
    )
