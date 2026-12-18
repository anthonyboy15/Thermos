"""Backtest histórico real (30d, velas 1h + funding horario real Hyperliquid) para S03 y S04."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from thermos.execution.shadow_paper import ShadowPaperEngine

HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"
CORE_MAJORS = {"BTC", "ETH", "SOL"}


def fetch_coin_1h_history(cli: httpx.Client, coin: str, days: int = 30) -> tuple[dict[int, tuple[float, float, float, float]], dict[int, float]]:
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - days * 86_400_000
    r = cli.post(
        HYPERLIQUID_INFO_URL,
        json={"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h", "startTime": start_ms, "endTime": now_ms}},
    )
    r.raise_for_status()
    candles = {
        (int(c["t"]) // 3_600_000): (float(c["o"]), float(c["h"]), float(c["l"]), float(c["c"]))
        for c in r.json()
    }
    fmap: dict[int, float] = {}
    cursor = start_ms
    for _ in range(3):
        fr = cli.post(HYPERLIQUID_INFO_URL, json={"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": now_ms})
        if fr.status_code != 200:
            break
        batch = fr.json()
        if not batch:
            break
        for f in batch:
            fmap[int(f["time"]) // 3_600_000] = float(f["fundingRate"])
        last_t = int(batch[-1]["time"])
        if last_t <= cursor or len(batch) < 500:
            break
        cursor = last_t + 1
    return candles, fmap


def _summarize(name: str, eq_curve: list[float], trades: list[dict[str, Any]]) -> dict[str, Any]:
    arr = np.array(eq_curve, dtype=np.float64)
    pk = np.maximum.accumulate(arr)
    dd = float(np.max((pk - arr) / np.maximum(pk, 1e-9)) * 100.0)
    wins = [t for t in trades if t["net_pnl_usd"] > 0]
    losses = [t for t in trades if t["net_pnl_usd"] <= 0]
    gw = sum(t["net_pnl_usd"] for t in wins)
    gl = abs(sum(t["net_pnl_usd"] for t in losses))
    return {
        "strategy": name,
        "final_eq": round(float(arr[-1]), 2),
        "return_30d_pct": round((arr[-1] / 100.0 - 1.0) * 100.0, 2),
        "max_dd_pct": round(dd, 2),
        "trades": len(trades),
        "win_rate_pct": round((len(wins) / len(trades) * 100.0) if trades else 0.0, 1),
        "profit_factor": round(gw / gl if gl > 1e-9 else (99.0 if gw > 0 else 0.0), 2),
    }


def sim_s03(histories: dict[str, tuple[dict[int, tuple[float, float, float, float]], dict[int, float]]], hours: list[int]) -> tuple[dict[str, Any], list[float]]:
    eng = ShadowPaperEngine(equity_usd=100.0, taker_fee_bps=4.5, maker_fee_bps=1.5)
    eq_curve = [100.0]
    for k, hr in enumerate(hours[73:], start=73):
        # Funding horario
        for c in list(eng.positions.keys()):
            cmap, fmap = histories[c]
            if hr in cmap:
                eng.apply_hourly_funding(c, cmap[hr][3], fmap.get(hr, 0.0))
        # SL protector 8% (SL-first)
        for c in list(eng.positions.keys()):
            cmap, _ = histories[c]
            if hr not in cmap:
                continue
            _, hi, lo, cl = cmap[hr]
            p = eng.positions[c]
            hit_sl = (lo <= p.stop_loss_price) if p.direction == 1 else (hi >= p.stop_loss_price)
            if hit_sl:
                eng.close_position(c, p.stop_loss_price, hr * 3_600_000, "STOP_LOSS", is_maker=False)
        # Rebalanceo cada 24h
        if k % 24 == 0:
            scores = []
            for c, (cmap, _) in histories.items():
                if hr in cmap and (hr - 24) in cmap and (hr - 72) in cmap:
                    closes = [cmap[h][3] for h in range(hr - 72, hr + 1) if h in cmap]
                    if len(closes) >= 60:
                        rvol = float(np.std(np.diff(np.log(np.maximum(closes, 1e-9)))) + 1e-4)
                        r24 = cmap[hr][3] / cmap[hr - 24][3] - 1.0
                        r72 = cmap[hr][3] / cmap[hr - 72][3] - 1.0
                        scores.append(((r24 + 0.5 * r72) / rvol, c))
            scores.sort(reverse=True)
            if len(scores) >= 4:
                desired = {c: 1 for _, c in scores[:2]} | {c: -1 for _, c in scores[-2:]}
                for c in list(eng.positions.keys()):
                    if desired.get(c) != eng.positions[c].direction and hr in histories[c][0]:
                        eng.close_position(c, histories[c][0][hr][3], hr * 3_600_000, "REBAL_24H", is_maker=False)
                ntl = max(11.0, 0.14 * eng.equity_usd)
                for c, d in desired.items():
                    if c not in eng.positions and hr in histories[c][0] and eng.equity_usd >= 75.0:
                        px = histories[c][0][hr][3]
                        eng.open_position(c, d, round(ntl / px, 4), px, 0.08, 0.25, hr * 3_600_000, 72, is_maker=True)
        # MTM
        mtm = eng.equity_usd
        for c, p in eng.positions.items():
            if hr in histories[c][0]:
                mtm += (histories[c][0][hr][3] - p.entry_price) * p.size_contracts * p.direction
        eq_curve.append(mtm)
    return _summarize("S03_MARKET_NEUTRAL", eq_curve, eng.closed_trades), eq_curve


def sim_s04(histories: dict[str, tuple[dict[int, tuple[float, float, float, float]], dict[int, float]]], hours: list[int]) -> tuple[dict[str, Any], list[float]]:
    eng = ShadowPaperEngine(equity_usd=100.0, taker_fee_bps=4.5, maker_fee_bps=1.5)
    eq_curve = [100.0]
    for hr in hours[73:]:
        for c in list(eng.positions.keys()):
            cmap, fmap = histories[c]
            if hr not in cmap:
                continue
            _, hi, lo, cl = cmap[hr]
            f1 = fmap.get(hr, 0.0)
            ann = f1 * 24.0 * 365.0 * 100.0
            eng.apply_hourly_funding(c, cl, f1)
            p = eng.positions[c]
            hit_sl = (lo <= p.stop_loss_price) if p.direction == 1 else (hi >= p.stop_loss_price)
            hit_tp = (hi >= p.take_profit_price) if p.direction == 1 else (lo <= p.take_profit_price)
            gone = (p.direction == 1 and ann > -10.0) or (p.direction == -1 and ann < 10.0)
            exp = hr * 3_600_000 >= p.max_hold_ts_ms
            if hit_sl or hit_tp or gone or exp:
                px = p.stop_loss_price if hit_sl else (p.take_profit_price if hit_tp else cl)
                eng.close_position(c, px, hr * 3_600_000, "SL" if hit_sl else ("TP" if hit_tp else "NORM/EXP"), is_maker=(hit_tp and not hit_sl))

        if len(eng.positions) < 2 and eng.equity_usd >= 75.0:
            cands = []
            for c, (cmap, fmap) in histories.items():
                if c in eng.positions or hr not in cmap:
                    continue
                ann = fmap.get(hr, 0.0) * 24.0 * 365.0 * 100.0
                if abs(ann) >= 45.0:
                    cands.append((abs(ann), 1 if ann < 0 else -1, c))
            cands.sort(reverse=True)
            ntl = max(12.0, 0.18 * eng.equity_usd)
            for _, d, c in cands[: 2 - len(eng.positions)]:
                px = histories[c][0][hr][3]
                eng.open_position(c, d, round(ntl / px, 4), px, 0.06, 0.12, hr * 3_600_000, 36, is_maker=True)

        mtm = eng.equity_usd
        for c, p in eng.positions.items():
            if hr in histories[c][0]:
                mtm += (histories[c][0][hr][3] - p.entry_price) * p.size_contracts * p.direction
        eq_curve.append(mtm)
    return _summarize("S04_FUNDING_EXTREME", eq_curve, eng.closed_trades), eq_curve


def main() -> None:
    with httpx.Client(timeout=12.0) as cli:
        mr = cli.post(HYPERLIQUID_INFO_URL, json={"type": "metaAndAssetCtxs"}).json()
        liq = []
        for m, ctx in zip(mr[0]["universe"], mr[1]):
            c = m["name"]
            if c in CORE_MAJORS:
                continue
            mark = float(ctx.get("markPx", 0) or 0)
            vlm = float(ctx.get("dayNtlVlm", 0) or 0)
            oi = float(ctx.get("openInterest", 0) or 0) * mark
            if vlm >= 3_000_000 and oi >= 1_000_000:
                liq.append((vlm, c))
        liq.sort(reverse=True)
        coins = [c for _, c in liq[:18]]
        print(f"Simulando 30d reales 1h + funding en {len(coins)} altcoins Hyperliquid: {coins}")
        histories = {}
        for c in coins:
            histories[c] = fetch_coin_1h_history(cli, c, days=30)
            time.sleep(0.12)

    all_hours = sorted({h for cmap, _ in histories.values() for h in cmap})
    r3, eq3 = sim_s03(histories, all_hours)
    r4, eq4 = sim_s04(histories, all_hours)
    print(r3)
    print(r4)
    Path("artifacts/s03_s04_backtest_30d.json").write_text(json.dumps({"coins": coins, "results": [r3, r4]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
