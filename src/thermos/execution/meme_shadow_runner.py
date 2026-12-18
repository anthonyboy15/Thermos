"""Runner 24/7 de Estrategia S02 (Altcoins/Memecoins Breakout + Blow-Off Short) en Paper Trading."""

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

from thermos.execution.hyperliquid_oms import HyperliquidOMS, OMSConfig, round_price_sigfigs
from thermos.execution.l2_tactical_calibrator import (
    compute_l2_orderbook_imbalance,
    select_calibrated_maker_offset_bps,
)
from thermos.execution.shadow_paper import ShadowPaperEngine, ShadowPosition
from thermos.risk.circuit_breakers import CircuitBreakerMonitor, RiskAccountState
from thermos.strategies.meme_blowoff import (
    HYPERLIQUID_INFO_URL,
    evaluate_meme_pattern_15m,
    scan_hyperliquid_alt_universe,
)


class MemeShadowRunner:
    """Orquestador 15m/24h para Estrategia S02 sobre los 235 perpetuos de Hyperliquid."""

    def __init__(
        self,
        out_dir: Path = Path("artifacts/strategies/meme_blowoff"),
        initial_equity_usd: float = 100.0,
        realistic_limit_fills: bool = True,
        max_open_positions: int = 2,
    ) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.out_dir / "shadow_ledger.jsonl"
        self.state_path = self.out_dir / "state.json"
        self.realistic_limit_fills = bool(realistic_limit_fills)
        self.max_open_positions = int(max_open_positions)

        self.engine = ShadowPaperEngine(equity_usd=initial_equity_usd, taker_fee_bps=4.5, maker_fee_bps=1.5)
        self.oms = HyperliquidOMS(OMSConfig(use_schedule_cancel=False, entry_alo_timeout_sec=60, max_ioc_chase_bps=12.0))
        self.risk_state = RiskAccountState(
            peak_equity_usd=initial_equity_usd,
            day_start_equity_usd=initial_equity_usd,
            week_start_equity_usd=initial_equity_usd,
            current_equity_usd=initial_equity_usd,
        )
        self.circuit_breaker = CircuitBreakerMonitor()
        self.last_funding_hour: int | None = None
        self.total_trades_closed: int = 0
        self.pending_orders: dict[str, dict[str, Any]] = {}
        self.funding_history_4h: dict[str, list[float]] = {}
        self._restore_state_from_disk()

    def _restore_state_from_disk(self) -> None:
        if not self.state_path.exists():
            return
        try:
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return
        eq = float(st.get("equity_usd", self.engine.equity_usd))
        peak = float(st.get("peak_equity_usd", max(eq, self.risk_state.peak_equity_usd)))
        self.engine.equity_usd = eq
        self.risk_state.current_equity_usd = eq
        self.risk_state.peak_equity_usd = max(peak, eq)
        self.total_trades_closed = int(st.get("total_trades_closed", 0))

        for coin, d in (st.get("open_positions_detail") or {}).items():
            if coin in self.engine.positions:
                continue
            direction = 1 if str(d.get("direction", "LONG")).upper() == "LONG" else -1
            self.engine.positions[coin] = ShadowPosition(
                symbol=coin,
                direction=direction,
                size_contracts=float(d.get("size_contracts", 0.0)),
                entry_price=float(d.get("entry_price", 0.0)),
                stop_loss_price=float(d.get("stop_loss_price", 0.0)),
                take_profit_price=float(d.get("take_profit_price", 0.0)),
                entry_ts_ms=int(d.get("entry_ts_ms", int(time.time() * 1000))),
                max_hold_ts_ms=int(d.get("max_hold_ts_ms", int(time.time() * 1000) + 36 * 3_600_000)),
            )

        for coin, po in (st.get("pending_limit_orders") or {}).items():
            if coin not in self.engine.positions:
                self.pending_orders[coin] = dict(po)

    def _fetch_live_universe_and_candles(
        self,
        now_ms: int,
        timeout: float = 12.0,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
        with httpx.Client(timeout=timeout) as cli:
            meta_resp = cli.post(HYPERLIQUID_INFO_URL, json={"type": "metaAndAssetCtxs"})
            meta_resp.raise_for_status()
            meta_raw = meta_resp.json()

            cands = scan_hyperliquid_alt_universe(meta_and_ctxs=meta_raw, top_k=12)
            cand_map = {c.coin: c for c in cands}

            # Asegurar que también consultamos monedas con posición o orden pendiente abierta
            universe = meta_raw[0]["universe"]
            ctxs = meta_raw[1]
            ctx_map = {u["name"]: ctx for u, ctx in zip(universe, ctxs)}
            coins_to_fetch = list(dict.fromkeys(list(cand_map.keys()) + list(self.engine.positions.keys()) + list(self.pending_orders.keys())))

            snap: dict[str, dict[str, Any]] = {}
            candles_by_coin: dict[str, list[dict[str, Any]]] = {}
            start_ms = now_ms - 196 * 900_000
            for coin in coins_to_fetch:
                try:
                    l2_resp = cli.post(HYPERLIQUID_INFO_URL, json={"type": "l2Book", "coin": coin})
                    l2_resp.raise_for_status()
                    levels = l2_resp.json().get("levels", [[], []])
                    bid0 = float(levels[0][0]["px"]) if levels[0] else 0.0
                    ask0 = float(levels[1][0]["px"]) if levels[1] else 0.0
                    obi = compute_l2_orderbook_imbalance(levels, depth=5)
                    ctx = ctx_map.get(coin, {})
                    mark_px = float(ctx.get("markPx", 0.0) or 0.0)
                    snap[coin] = {
                        "bid": bid0,
                        "ask": ask0,
                        "mid": 0.5 * (bid0 + ask0) if (bid0 > 0 and ask0 > 0) else mark_px,
                        "obi": round(obi, 4),
                        "funding_1h": float(ctx.get("funding", 0.0) or 0.0),
                        "open_interest": float(ctx.get("openInterest", 0.0) or 0.0),
                    }
                    c_resp = cli.post(
                        HYPERLIQUID_INFO_URL,
                        json={"type": "candleSnapshot", "req": {"coin": coin, "interval": "15m", "startTime": start_ms, "endTime": now_ms}},
                    )
                    c_resp.raise_for_status()
                    candles_by_coin[coin] = c_resp.json()
                except Exception:
                    continue

            watchlist = [
                {
                    "coin": c.coin,
                    "ret_24h_pct": c.ret_24h_pct,
                    "day_vlm_m": round(c.day_ntl_vlm / 1e6, 2),
                    "oi_m": round(c.oi_usd / 1e6, 2),
                    "funding_ann_pct": round(c.funding_1h * 24 * 365 * 100, 1),
                }
                for c in cands
            ]
        return snap, candles_by_coin, watchlist

    def _process_pending_orders(
        self,
        snap: dict[str, dict[str, Any]],
        candles_by_coin: dict[str, list[dict[str, Any]]],
        ts_ms: int,
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for coin in list(self.pending_orders.keys()):
            po = self.pending_orders.pop(coin)
            if coin in self.engine.positions or coin not in snap:
                continue
            direction = int(po["direction"])
            lim_px = float(po["limit_price"])
            sz = float(po["size_contracts"])
            mid = float(snap[coin]["mid"])
            bid = float(snap[coin].get("bid") or mid)
            ask = float(snap[coin].get("ask") or mid)
            cs = candles_by_coin.get(coin, [])
            last_c = cs[-2] if len(cs) >= 2 else (cs[-1] if cs else {})
            hi_15 = float(last_c.get("h", mid))
            lo_15 = float(last_c.get("l", mid))
            sl_pct = float(po.get("sl_pct", 0.045 if direction == 1 else 0.050))
            tp_pct = float(po.get("tp_pct", 0.12 if direction == 1 else 0.14))

            maker_hit = (lo_15 <= lim_px or ask <= lim_px) if direction == 1 else (hi_15 >= lim_px or bid >= lim_px)
            if maker_hit:
                self.engine.open_position(
                    symbol=coin, direction=direction, size_contracts=sz, fill_price=lim_px,
                    stop_loss_pct=sl_pct, take_profit_pct=tp_pct, ts_ms=ts_ms, holding_max_hours=36, is_maker=True,
                )
                events.append({"coin": coin, "status": "FILLED_MAKER", "fill_px": lim_px})
                continue

            exec_px = ask if direction == 1 else bid
            chase_bps = abs(exec_px - lim_px) / max(lim_px, 1e-9) * 10_000.0
            if chase_bps <= self.oms.cfg.max_ioc_chase_bps:
                self.engine.open_position(
                    symbol=coin, direction=direction, size_contracts=sz, fill_price=exec_px,
                    stop_loss_pct=sl_pct, take_profit_pct=tp_pct, ts_ms=ts_ms, holding_max_hours=36, is_maker=False,
                )
                events.append({"coin": coin, "status": "FILLED_IOC_TAKER", "fill_px": exec_px, "chase_bps": round(chase_bps, 2)})
            else:
                events.append({"coin": coin, "status": "EXPIRED_UNFILLED", "limit_px": lim_px, "chase_bps": round(chase_bps, 2)})
        return events

    def run_cycle(
        self,
        snap: dict[str, dict[str, Any]] | None = None,
        candles_by_coin: dict[str, list[dict[str, Any]]] | None = None,
        watchlist: list[dict[str, Any]] | None = None,
        now_ts_ms: int | None = None,
    ) -> dict[str, Any]:
        ts_ms = now_ts_ms or int(datetime.now(timezone.utc).timestamp() * 1000)
        dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
        cur_hour = ts_ms // 3_600_000

        if snap is None or candles_by_coin is None:
            snap, candles_by_coin, live_wl = self._fetch_live_universe_and_candles(ts_ms)
            if watchlist is None:
                watchlist = live_wl
        elif watchlist is None:
            watchlist = []

        pending_fill_events = self._process_pending_orders(snap, candles_by_coin, ts_ms)

        # 1. Funding horario
        if self.last_funding_hour != cur_hour:
            self.last_funding_hour = cur_hour
            for coin in list(self.engine.positions.keys()):
                if coin in snap:
                    fr = snap[coin]["funding_1h"]
                    self.engine.apply_hourly_funding(coin, snap[coin]["mid"], fr)
                    self.funding_history_4h.setdefault(coin, []).append(fr * 4.0)
                    self.funding_history_4h[coin] = self.funding_history_4h[coin][-6:]

        # 2. Gestión de salidas (SL-first sobre 15m + Trailing ATR 15m + Funding Bleed + Max Hold 36h)
        closed_events: list[dict[str, Any]] = []
        for coin in list(self.engine.positions.keys()):
            if coin not in snap:
                continue
            pos = self.engine.positions[coin]
            mid = snap[coin]["mid"]
            cs = candles_by_coin.get(coin, [])
            last_c = cs[-2] if len(cs) >= 2 else (cs[-1] if cs else {})
            hi_15 = float(last_c.get("h", mid))
            lo_15 = float(last_c.get("l", mid))

            hit_sl = (lo_15 <= pos.stop_loss_price or mid <= pos.stop_loss_price) if pos.direction == 1 else (hi_15 >= pos.stop_loss_price or mid >= pos.stop_loss_price)
            hit_tp = (hi_15 >= pos.take_profit_price or mid >= pos.take_profit_price) if pos.direction == 1 else (lo_15 <= pos.take_profit_price or mid <= pos.take_profit_price)
            bleed = self.oms.should_trigger_funding_bleed_exit(self.funding_history_4h.get(coin, []), is_long=(pos.direction == 1))
            expired = ts_ms >= pos.max_hold_ts_ms

            if hit_sl or hit_tp or bleed or expired:
                reason = "STOP_LOSS" if hit_sl else ("TAKE_PROFIT" if hit_tp else ("FUNDING_BLEED" if bleed else "MAX_HOLD_36H"))
                exit_px = pos.stop_loss_price if hit_sl else (pos.take_profit_price if hit_tp else mid)
                closed_events.append(self.engine.close_position(coin, exit_px, ts_ms, reason, is_maker=(hit_tp and not hit_sl)))
            else:
                atr_15 = mid * 0.01
                if len(cs) >= 15:
                    trs = [float(x["h"]) - float(x["l"]) for x in cs[-15:-1]]
                    atr_15 = float(np.mean(trs))
                new_sl = self.oms.compute_trailing_sl_update(
                    is_buy=(pos.direction == 1), entry_px=pos.entry_price, current_px=mid,
                    current_sl_px=pos.stop_loss_price, atr_px=max(atr_15, mid * 0.004),
                )
                if new_sl is not None:
                    pos.stop_loss_price = new_sl

        self.total_trades_closed += len(closed_events)

        # 3. Evaluación de patrones 15m en los candidatos líquidos
        self.risk_state.current_equity_usd = self.engine.equity_usd
        self.risk_state.peak_equity_usd = max(self.risk_state.peak_equity_usd, self.engine.equity_usd)
        can_trade, _ = self.circuit_breaker.check_account(self.risk_state)

        signals_log: list[dict[str, Any]] = []
        actionable = []
        for coin, cs in candles_by_coin.items():
            if coin not in snap or len(cs) < 48:
                continue
            # Usar velas cerradas hasta [-1] (o [-2] si la última es en curso en vivo)
            sig = evaluate_meme_pattern_15m(
                coin=coin,
                candles_15m=cs,
                funding_1h=snap[coin]["funding_1h"],
                l2_obi=snap[coin]["obi"],
            )
            signals_log.append({
                "coin": coin,
                "phase": sig.phase,
                "conv": sig.conviction,
                "ret_48h_low": sig.ret_from_48h_low_pct,
                "ret_6h_high": sig.ret_from_6h_high_pct,
                "reason": sig.reason,
            })
            if sig.direction != 0 and coin not in self.engine.positions and coin not in self.pending_orders:
                actionable.append(sig)

        actionable.sort(key=lambda s: s.conviction, reverse=True)
        slots = max(0, self.max_open_positions - len(self.engine.positions) - len(self.pending_orders))
        if can_trade and slots > 0:
            for sig in actionable[:slots]:
                mid = snap[sig.coin]["mid"]
                if mid <= 0:
                    continue
                is_buy = sig.direction == 1
                notional = float(np.clip(0.28 * self.engine.equity_usd, 11.0, 15.0))
                if notional < 10.50:
                    continue
                off_bps = select_calibrated_maker_offset_bps(is_buy=is_buy, volume_imbalance=sig.vol_imb_15m, l2_obi=snap[sig.coin]["obi"])
                lim_px = round_price_sigfigs(mid * (1.0 - off_bps / 10_000.0) if is_buy else mid * (1.0 + off_bps / 10_000.0))
                sz = round(notional / lim_px, 4)
                sl_pct = 0.045 if is_buy else 0.050
                tp_pct = 0.12 if is_buy else 0.14
                if self.realistic_limit_fills:
                    self.pending_orders[sig.coin] = {
                        "coin": sig.coin,
                        "direction": sig.direction,
                        "size_contracts": sz,
                        "limit_price": lim_px,
                        "notional_usd": round(notional, 2),
                        "sl_pct": sl_pct,
                        "tp_pct": tp_pct,
                        "phase": sig.phase,
                        "created_ts_ms": ts_ms,
                    }
                else:
                    self.engine.open_position(
                        symbol=sig.coin, direction=sig.direction, size_contracts=sz, fill_price=lim_px,
                        stop_loss_pct=sl_pct, take_profit_pct=tp_pct, ts_ms=ts_ms, holding_max_hours=36, is_maker=True,
                    )

        open_positions_detail = {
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
            "strategy_id": "meme_blowoff",
            "ts_utc": dt.isoformat(),
            "equity_usd": round(self.engine.equity_usd, 4),
            "peak_equity_usd": round(self.risk_state.peak_equity_usd, 4),
            "total_trades_closed": self.total_trades_closed,
            "open_positions": list(self.engine.positions.keys()),
            "open_positions_detail": open_positions_detail,
            "pending_limit_orders": self.pending_orders,
            "pending_fill_events": pending_fill_events,
            "closed_this_tick": closed_events,
            "watchlist": watchlist[:12],
            "signals_log": signals_log[:12],
            "l2_snapshot": {k: snap[k] for k in list(snap.keys())[:8]},
        }
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        tmp_state = self.state_path.with_suffix(".json.tmp")
        tmp_state.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(tmp_state, self.state_path)
        return record


def main() -> None:
    p = argparse.ArgumentParser(description="THERMOS S02 Alt/Meme Blow-Off Shadow Runner")
    p.add_argument("--once", action="store_true")
    p.add_argument("--interval-sec", type=int, default=900)
    args = p.parse_args()

    runner = MemeShadowRunner()
    while True:
        rec = runner.run_cycle()
        print(
            f"[{rec['ts_utc']}] S02 eq=${rec['equity_usd']:.2f} pos={rec['open_positions']} "
            f"pending={list(rec['pending_limit_orders'].keys())} scanned={len(rec['signals_log'])}",
            flush=True,
        )
        if args.once:
            break
        time.sleep(max(30, args.interval_sec))


if __name__ == "__main__":
    main()
