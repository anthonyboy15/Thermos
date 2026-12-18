"""Backtest histórico pesimista (15m SL-first + Funding horario real) para Estrategia S02 (Alt/Meme)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from thermos.execution.hyperliquid_oms import HyperliquidOMS, OMSConfig
from thermos.execution.shadow_paper import ShadowPaperEngine
from thermos.strategies.meme_blowoff import evaluate_meme_pattern_15m, scan_hyperliquid_alt_universe

HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"


def fetch_coin_15m_history(cli: httpx.Client, coin: str, days: int = 30) -> tuple[list[dict[str, Any]], dict[int, float]]:
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - days * 86_400_000
    r = cli.post(
        HYPERLIQUID_INFO_URL,
        json={"type": "candleSnapshot", "req": {"coin": coin, "interval": "15m", "startTime": start_ms, "endTime": now_ms}},
    )
    r.raise_for_status()
    candles = r.json()

    fund_map: dict[int, float] = {}
    cursor = start_ms
    for _ in range(4):
        fr = cli.post(HYPERLIQUID_INFO_URL, json={"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": now_ms})
        if fr.status_code != 200:
            break
        batch = fr.json()
        if not batch:
            break
        for f in batch:
            fund_map[(int(f["time"]) // 3_600_000) * 3_600_000] = float(f["fundingRate"])
        last_t = int(batch[-1]["time"])
        if last_t <= cursor or len(batch) < 500:
            break
        cursor = last_t + 1

    return candles, fund_map


def simulate_s02_mode(
    histories: dict[str, tuple[list[dict[str, Any]], dict[int, float]]],
    mode: str,
    allow_long: bool,
    allow_short: bool,
) -> dict[str, Any]:
    engine = ShadowPaperEngine(equity_usd=50.0, taker_fee_bps=4.5, maker_fee_bps=1.5)
    oms = HyperliquidOMS(OMSConfig(use_schedule_cancel=False))

    # Alinear todos los timestamps 15m comunes
    all_ts = sorted({int(c["t"]) for candles, _ in histories.values() for c in candles})
    idx_map = {coin: {int(c["t"]): i for i, c in enumerate(candles)} for coin, (candles, _) in histories.items()}
    equity_curve = [50.0]
    last_hour = None

    for ts in all_ts[192:]:
        cur_hour = ts // 3_600_000
        # 1. Funding horario
        if last_hour != cur_hour:
            last_hour = cur_hour
            for coin in list(engine.positions.keys()):
                candles, fmap = histories[coin]
                i = idx_map[coin].get(ts)
                if i is not None:
                    engine.apply_hourly_funding(coin, float(candles[i]["c"]), fmap.get(cur_hour * 3_600_000, 0.0))

        # 2. Revisar SL/TP (pesimista SL-first) + Trailing SL + Max Hold 36h
        for coin in list(engine.positions.keys()):
            candles, _ = histories[coin]
            i = idx_map[coin].get(ts)
            if i is None:
                continue
            c = candles[i]
            hi, lo, mid = float(c["h"]), float(c["l"]), float(c["c"])
            pos = engine.positions[coin]
            hit_sl = (lo <= pos.stop_loss_price) if pos.direction == 1 else (hi >= pos.stop_loss_price)
            hit_tp = (hi >= pos.take_profit_price) if pos.direction == 1 else (lo <= pos.take_profit_price)
            expired = ts >= pos.max_hold_ts_ms
            if hit_sl or hit_tp or expired:
                reason = "STOP_LOSS" if hit_sl else ("TAKE_PROFIT" if hit_tp else "MAX_HOLD_36H")
                px = pos.stop_loss_price if hit_sl else (pos.take_profit_price if hit_tp else mid)
                engine.close_position(coin, px, ts, reason, is_maker=(hit_tp and not hit_sl))
            else:
                # ATR_15m rápido sobre últimas 14 velas
                win = candles[max(0, i - 14) : i + 1]
                atr_15 = float(np.mean([float(x["h"]) - float(x["l"]) for x in win])) if win else mid * 0.01
                new_sl = oms.compute_trailing_sl_update(
                    is_buy=(pos.direction == 1),
                    entry_px=pos.entry_price,
                    current_px=mid,
                    current_sl_px=pos.stop_loss_price,
                    atr_px=max(atr_15, mid * 0.004),
                )
                if new_sl is not None:
                    pos.stop_loss_price = new_sl

        # 3. Nuevas entradas (máx 2 posiciones simultáneas, $12.50-$15.00 por trade)
        if len(engine.positions) < 2:
            cands = []
            for coin, (candles, fmap) in histories.items():
                if coin in engine.positions:
                    continue
                i = idx_map[coin].get(ts)
                if i is None or i < 48:
                    continue
                sig = evaluate_meme_pattern_15m(
                    coin,
                    candles[max(0, i - 192) : i + 1],
                    funding_1h=fmap.get(cur_hour * 3_600_000, 0.0),
                    allow_long_breakout=allow_long,
                    allow_short_blowoff=allow_short,
                )
                if sig.direction != 0:
                    cands.append((sig, float(candles[i]["c"])))
            cands.sort(key=lambda x: x[0].conviction, reverse=True)
            for sig, px in cands[: 2 - len(engine.positions)]:
                notional = float(np.clip(0.28 * engine.equity_usd, 11.0, 15.0))
                if engine.equity_usd < 37.5 or px <= 0:
                    continue
                sz = round(notional / px, 4)
                sl_pct = 0.045 if sig.direction == 1 else 0.050
                tp_pct = 0.12 if sig.direction == 1 else 0.14
                engine.open_position(
                    symbol=sig.coin,
                    direction=sig.direction,
                    size_contracts=sz,
                    fill_price=px,
                    stop_loss_pct=sl_pct,
                    take_profit_pct=tp_pct,
                    ts_ms=ts,
                    holding_max_hours=36,
                    is_maker=False,
                )

        equity_curve.append(engine.equity_usd)

    # Cerrar posiciones remanentes al final para reporte limpio
    for coin in list(engine.positions.keys()):
        candles, _ = histories[coin]
        engine.close_position(coin, float(candles[-1]["c"]), int(candles[-1]["t"]), "EOD_CLOSE", is_maker=False)
    equity_curve.append(engine.equity_usd)

    eq_arr = np.array(equity_curve, dtype=np.float64)
    peaks = np.maximum.accumulate(eq_arr)
    max_dd = float(np.max((peaks - eq_arr) / np.maximum(peaks, 1e-9)) * 100.0)
    trades = engine.closed_trades
    wins = [t for t in trades if t["net_pnl_usd"] > 0]
    losses = [t for t in trades if t["net_pnl_usd"] <= 0]
    gross_win = sum(t["net_pnl_usd"] for t in wins)
    gross_loss = abs(sum(t["net_pnl_usd"] for t in losses))
    pf = gross_win / gross_loss if gross_loss > 1e-9 else (99.0 if gross_win > 0 else 0.0)
    return {
        "mode": mode,
        "final_equity_usd": round(engine.equity_usd, 2),
        "total_return_pct": round(((engine.equity_usd / 50.0) - 1.0) * 100.0, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "total_trades": len(trades),
        "win_rate_pct": round((len(wins) / len(trades) * 100.0) if trades else 0.0, 1),
        "profit_factor": round(pf, 2),
    }


def main() -> None:
    with httpx.Client(timeout=12.0) as cli:
        cands = scan_hyperliquid_alt_universe(min_day_vlm_usd=3_000_000, min_oi_usd=1_000_000, min_abs_ret_24h_pct=1.0, top_k=15)
        coins = [c.coin for c in cands]
        print(f"Backtesting 30d 15m on {len(coins)} liquid alts/memes: {coins}")
        histories = {}
        for coin in coins:
            histories[coin] = fetch_coin_15m_history(cli, coin, days=30)
            time.sleep(0.15)

    results = [
        simulate_s02_mode(histories, "FASE_A_LONG_ONLY", allow_long=True, allow_short=False),
        simulate_s02_mode(histories, "FASE_B_SHORT_ONLY", allow_long=False, allow_short=True),
        simulate_s02_mode(histories, "COMBINED_A_AND_B", allow_long=True, allow_short=True),
    ]
    for r in results:
        print(r)
    out = Path("artifacts/s02_meme_backtest_30d.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"coins": coins, "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
