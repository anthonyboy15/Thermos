"""Estrategia S03: Momentum Market-Neutral (Long Top-2 fuertes / Short Bottom-2 débiles, beta ~ 0)."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from thermos.execution.shadow_paper import ShadowPaperEngine, ShadowPosition

HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"
CORE_MAJORS = {"BTC", "ETH", "SOL"}


def rank_market_neutral_candidates(
    meta_and_ctxs: list[Any],
    candles_1h_by_coin: dict[str, list[dict[str, Any]]],
    min_day_vlm_usd: float = 5_000_000.0,
    min_oi_usd: float = 2_000_000.0,
    max_candidates: int = 18,
) -> list[dict[str, Any]]:
    """Puntúa altcoins líquidas por momentum ajustado a volatilidad (ret_24h + 0.5*ret_72h) / rvol."""
    universe = meta_and_ctxs[0]["universe"]
    ctxs = meta_and_ctxs[1]
    ranked: list[dict[str, Any]] = []
    for meta, ctx in zip(universe, ctxs):
        coin = str(meta.get("name", ""))
        if not coin or coin in CORE_MAJORS:
            continue
        mark = float(ctx.get("markPx", 0.0) or 0.0)
        vlm = float(ctx.get("dayNtlVlm", 0.0) or 0.0)
        oi_usd = float(ctx.get("openInterest", 0.0) or 0.0) * mark
        if mark <= 0 or vlm < min_day_vlm_usd or oi_usd < min_oi_usd:
            continue
        cs = candles_1h_by_coin.get(coin, [])
        if len(cs) < 73:
            continue
        closes = np.array([float(c["c"]) for c in cs], dtype=np.float64)
        rets_1h = np.diff(np.log(np.maximum(closes, 1e-9)))
        rvol = float(np.std(rets_1h[-72:]) + 1e-4)
        ret_24h = float(closes[-1] / closes[-25] - 1.0)
        ret_72h = float(closes[-1] / closes[-73] - 1.0)
        score = float((ret_24h + 0.5 * ret_72h) / rvol)
        ranked.append(
            {
                "coin": coin,
                "mark_px": mark,
                "ret_24h_pct": round(ret_24h * 100.0, 2),
                "ret_72h_pct": round(ret_72h * 100.0, 2),
                "score": round(score, 3),
                "funding_1h": float(ctx.get("funding", 0.0) or 0.0),
                "day_vlm_m": round(vlm / 1e6, 2),
            }
        )
    ranked.sort(key=lambda x: x["score"], reverse=True)
    return ranked[:max_candidates] if len(ranked) <= max_candidates else (ranked[: max_candidates // 2] + ranked[-(max_candidates // 2) :])


class MarketNeutralShadowRunner:
    """Runner 24/7 para S03 (Dollar-Neutral: Long Top-2 / Short Bottom-2, SL 8% protector, rebalance 24h)."""

    def __init__(
        self,
        out_dir: Path = Path("artifacts/strategies/market_neutral_ls"),
        initial_equity_usd: float = 100.0,
        legs_per_side: int = 2,
    ) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.out_dir / "shadow_ledger.jsonl"
        self.state_path = self.out_dir / "state.json"
        self.legs_per_side = int(legs_per_side)

        self.engine = ShadowPaperEngine(equity_usd=initial_equity_usd, taker_fee_bps=4.5, maker_fee_bps=1.5)
        self.last_funding_hour: int | None = None
        self.last_rebalance_day: int | None = None
        self.total_trades_closed: int = 0
        self._restore_state()

    def _restore_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return
        self.engine.equity_usd = float(st.get("equity_usd", self.engine.equity_usd))
        self.total_trades_closed = int(st.get("total_trades_closed", 0))
        self.last_rebalance_day = st.get("last_rebalance_day")
        for coin, d in (st.get("open_positions_detail") or {}).items():
            direction = 1 if str(d.get("direction", "LONG")).upper() == "LONG" else -1
            self.engine.positions[coin] = ShadowPosition(
                symbol=coin,
                direction=direction,
                size_contracts=float(d.get("size_contracts", 0.0)),
                entry_price=float(d.get("entry_price", 0.0)),
                stop_loss_price=float(d.get("stop_loss_price", 0.0)),
                take_profit_price=float(d.get("take_profit_price", 0.0)),
                entry_ts_ms=int(d.get("entry_ts_ms", int(time.time() * 1000))),
                max_hold_ts_ms=int(d.get("max_hold_ts_ms", int(time.time() * 1000) + 48 * 3_600_000)),
            )

    def _fetch_universe(self, now_ms: int) -> tuple[list[Any], dict[str, list[dict[str, Any]]], dict[str, dict[str, float]]]:
        with httpx.Client(timeout=12.0) as cli:
            mr = cli.post(HYPERLIQUID_INFO_URL, json={"type": "metaAndAssetCtxs"})
            mr.raise_for_status()
            meta_raw = mr.json()
            u, ctxs = meta_raw[0]["universe"], meta_raw[1]
            # Seleccionar top 16 más líquidas (excluyendo BTC/ETH/SOL) para limitar peticiones
            liq = []
            snap: dict[str, dict[str, float]] = {}
            for meta, ctx in zip(u, ctxs):
                coin = str(meta.get("name", ""))
                mark = float(ctx.get("markPx", 0.0) or 0.0)
                vlm = float(ctx.get("dayNtlVlm", 0.0) or 0.0)
                oi_usd = float(ctx.get("openInterest", 0.0) or 0.0) * mark
                if mark > 0:
                    snap[coin] = {"mid": mark, "funding_1h": float(ctx.get("funding", 0.0) or 0.0), "day_vlm_m": round(vlm / 1e6, 2)}
                if coin not in CORE_MAJORS and vlm >= 5_000_000 and oi_usd >= 2_000_000:
                    liq.append((vlm, coin))
            liq.sort(reverse=True)
            coins = list(dict.fromkeys([c for _, c in liq[:16]] + list(self.engine.positions.keys())))

            candles_map: dict[str, list[dict[str, Any]]] = {}
            start_ms = now_ms - 80 * 3_600_000
            for coin in coins:
                try:
                    cr = cli.post(
                        HYPERLIQUID_INFO_URL,
                        json={"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h", "startTime": start_ms, "endTime": now_ms}},
                    )
                    if cr.status_code == 200:
                        candles_map[coin] = cr.json()
                except Exception:
                    continue
        return meta_raw, candles_map, snap

    def run_cycle(
        self,
        meta_raw: list[Any] | None = None,
        candles_1h: dict[str, list[dict[str, Any]]] | None = None,
        snap: dict[str, dict[str, float]] | None = None,
        now_ts_ms: int | None = None,
    ) -> dict[str, Any]:
        ts_ms = now_ts_ms or int(datetime.now(timezone.utc).timestamp() * 1000)
        dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
        cur_hour = ts_ms // 3_600_000
        cur_day = ts_ms // 86_400_000

        if meta_raw is None or candles_1h is None or snap is None:
            meta_raw, candles_1h, snap = self._fetch_universe(ts_ms)

        # 1. Funding horario
        if self.last_funding_hour != cur_hour:
            self.last_funding_hour = cur_hour
            for coin in list(self.engine.positions.keys()):
                if coin in snap:
                    self.engine.apply_hourly_funding(coin, snap[coin]["mid"], snap[coin]["funding_1h"])

        # 2. Stop-Loss protector 8% por pata
        closed_events: list[dict[str, Any]] = []
        for coin in list(self.engine.positions.keys()):
            if coin not in snap:
                continue
            pos = self.engine.positions[coin]
            mid = snap[coin]["mid"]
            hit_sl = (mid <= pos.stop_loss_price) if pos.direction == 1 else (mid >= pos.stop_loss_price)
            if hit_sl:
                closed_events.append(self.engine.close_position(coin, mid, ts_ms, "STOP_LOSS", is_maker=False))

        # 3. Ranking Market-Neutral y rebalanceo cada 24h
        ranked = rank_market_neutral_candidates(meta_raw, candles_1h)
        if self.last_rebalance_day != cur_day and len(ranked) >= self.legs_per_side * 2:
            self.last_rebalance_day = cur_day
            longs = [r["coin"] for r in ranked[: self.legs_per_side]]
            shorts = [r["coin"] for r in ranked[-self.legs_per_side :]]
            desired = {c: 1 for c in longs} | {c: -1 for c in shorts}

            # Cerrar patas que salieron o cambiaron de lado
            for coin in list(self.engine.positions.keys()):
                if desired.get(coin) != self.engine.positions[coin].direction and coin in snap:
                    closed_events.append(self.engine.close_position(coin, snap[coin]["mid"], ts_ms, "REBALANCE_24H", is_maker=False))

            # Abrir nuevas patas dollar-neutral ($14 en $100 -> 0.14x cada pata, 0.56x bruto, ~0x neto)
            leg_notional = max(11.0, round(0.14 * self.engine.equity_usd, 2))
            if self.engine.equity_usd >= 75.0:
                for coin, direction in desired.items():
                    if coin in self.engine.positions or coin not in snap:
                        continue
                    px = snap[coin]["mid"]
                    if px <= 0:
                        continue
                    sz = round(leg_notional / px, 4)
                    self.engine.open_position(
                        symbol=coin, direction=direction, size_contracts=sz, fill_price=px,
                        stop_loss_pct=0.08, take_profit_pct=0.25, ts_ms=ts_ms, holding_max_hours=72, is_maker=True,
                    )

        self.total_trades_closed += len(closed_events)
        open_pos_detail = {
            c: {
                "direction": "LONG" if p.direction == 1 else "SHORT",
                "entry_price": round(p.entry_price, 6),
                "size_contracts": round(p.size_contracts, 4),
                "notional_usd": round(p.size_contracts * snap.get(c, {}).get("mid", p.entry_price), 2),
                "stop_loss_price": round(p.stop_loss_price, 6),
                "take_profit_price": round(p.take_profit_price, 6),
                "entry_ts_ms": p.entry_ts_ms,
                "max_hold_ts_ms": p.max_hold_ts_ms,
                "unrealized_pnl_usd": round((snap.get(c, {}).get("mid", p.entry_price) - p.entry_price) * p.size_contracts * p.direction, 4),
            }
            for c, p in self.engine.positions.items()
        }
        record = {
            "strategy_id": "market_neutral_ls",
            "ts_utc": dt.isoformat(),
            "equity_usd": round(self.engine.equity_usd, 4),
            "peak_equity_usd": round(max(self.engine.equity_usd, 100.0), 4),
            "total_trades_closed": self.total_trades_closed,
            "last_rebalance_day": self.last_rebalance_day,
            "open_positions": list(self.engine.positions.keys()),
            "open_positions_detail": open_pos_detail,
            "closed_this_tick": closed_events,
            "watchlist": ranked[:12],
        }
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)
        return record


def main() -> None:
    p = argparse.ArgumentParser(description="THERMOS S03 Market-Neutral Shadow Runner")
    p.add_argument("--once", action="store_true")
    p.add_argument("--interval-sec", type=int, default=900)
    args = p.parse_args()
    r = MarketNeutralShadowRunner()
    while True:
        rec = r.run_cycle()
        print(f"[{rec['ts_utc']}] S03 eq=${rec['equity_usd']:.2f} pos={rec['open_positions']} ranked={len(rec['watchlist'])}", flush=True)
        if args.once:
            break
        time.sleep(max(30, args.interval_sec))


if __name__ == "__main__":
    main()
