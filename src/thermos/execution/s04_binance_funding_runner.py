"""Runner 24/7 para S04 v2: Anomalías de Funding Extremo sobre los 500+ perpetuos USDT de Binance Futures.

Corrige los 5 fallos operativos detectados en la auditoría de S04 v1 (Hyperliquid):
1. Filtros reales por símbolo desde `/fapi/v1/exchangeInfo` (tickSize, stepSize, minQty, minNotional).
2. Intervalo de funding variable real (`1h` / `4h` / `8h`) desde `/fapi/v1/fundingInfo` y `nextFundingTime`.
3. Compuerta de Libro de Órdenes L2 (`/fapi/v1/depth?limit=20`): spread máximo, profundidad mínima y OBI.
4. Gestión de SL/TP usando `high`/`low` de velas recientes (`5m`, SL-first) + cooldown 12h tras `STOP_LOSS`.
5. Persistencia completa de `fees_paid_usd`, `funding_paid_usd`, `next_funding_ts_ms` y `sl_cooldown_until_ms`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from decimal import ROUND_DOWN, Decimal
from pathlib import Path
from typing import Any

import httpx

from thermos.execution.shadow_paper import ShadowPaperEngine, ShadowPosition

BINANCE_FAPI_URL = "https://fapi.binance.com"


def _quantize_down(value: float, step: str) -> float:
    """Redondea hacia abajo respetando exactamente stepSize o tickSize del exchange."""
    d_step = Decimal(str(step))
    if d_step <= 0:
        return float(value)
    return float((Decimal(str(value)) / d_step).to_integral_value(rounding=ROUND_DOWN) * d_step)


def _compute_l2_metrics(depth_json: dict[str, Any]) -> dict[str, float]:
    """Calcula spread (bps), profundidad top-20 (USD) y Order Book Imbalance (OBI) [-1..+1]."""
    bids = [(float(p), float(q)) for p, q in (depth_json.get("bids") or [])]
    asks = [(float(p), float(q)) for p, q in (depth_json.get("asks") or [])]
    if not bids or not asks:
        return {"best_bid": 0.0, "best_ask": 0.0, "mid": 0.0, "spread_bps": 9999.0, "bid_usd": 0.0, "ask_usd": 0.0, "obi": 0.0}
    best_bid = bids[0][0]
    best_ask = asks[0][0]
    mid = 0.5 * (best_bid + best_ask)
    spread_bps = ((best_ask - best_bid) / max(mid, 1e-12)) * 10_000.0
    bid_usd = sum(p * q for p, q in bids)
    ask_usd = sum(p * q for p, q in asks)
    tot = bid_usd + ask_usd
    obi = ((bid_usd - ask_usd) / tot) if tot > 0 else 0.0
    return {
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid": mid,
        "spread_bps": round(spread_bps, 2),
        "bid_usd": round(bid_usd, 2),
        "ask_usd": round(ask_usd, 2),
        "obi": round(obi, 4),
    }


def _extract_symbol_filters(exchange_info: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extrae reglas exactas de ejecución para todos los perpetuos USDT en TRADING."""
    out: dict[str, dict[str, Any]] = {}
    for s in exchange_info.get("symbols") or []:
        if s.get("status") != "TRADING" or s.get("contractType") != "PERPETUAL" or s.get("quoteAsset") != "USDT":
            continue
        sym = str(s["symbol"])
        tick_size = "0.0001"
        step_size = "1"
        min_qty = 0.0
        min_notional = 5.0
        for f in s.get("filters") or []:
            ft = f.get("filterType")
            if ft == "PRICE_FILTER":
                tick_size = str(f.get("tickSize", tick_size))
            elif ft == "LOT_SIZE":
                step_size = str(f.get("stepSize", step_size))
                min_qty = float(f.get("minQty", 0.0) or 0.0)
            elif ft == "MIN_NOTIONAL":
                min_notional = float(f.get("notional", 5.0) or 5.0)
        out[sym] = {
            "tick_size": tick_size,
            "step_size": step_size,
            "min_qty": min_qty,
            "min_notional": min_notional,
        }
    return out


class BinanceFundingExtremeRunner:
    """Runner 24/7 para S04 v2 sobre Binance Futures USDT Perpetuals (500+ pares + L2 real)."""

    def __init__(
        self,
        out_dir: Path = Path("artifacts/strategies/funding_extreme_binance"),
        initial_equity_usd: float = 100.0,
        max_open_positions: int = 2,
        base_alloc_pct: float = 0.18,
        min_day_vlm_usd: float = 3_000_000.0,
        min_abs_ann_funding_pct: float = 45.0,
        max_spread_bps: float = 20.0,
        min_l2_depth_usd: float = 10_000.0,
        max_abs_adverse_obi: float = 0.35,
        sl_pct: float = 0.06,
        tp_pct: float = 0.12,
        max_hold_hours: int = 36,
        sl_cooldown_hours: float = 12.0,
    ) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.out_dir / "shadow_ledger.jsonl"
        self.state_path = self.out_dir / "state.json"

        self.max_open_positions = int(max_open_positions)
        self.base_alloc_pct = float(base_alloc_pct)
        self.min_day_vlm_usd = float(min_day_vlm_usd)
        self.min_abs_ann_funding_pct = float(min_abs_ann_funding_pct)
        self.max_spread_bps = float(max_spread_bps)
        self.min_l2_depth_usd = float(min_l2_depth_usd)
        self.max_abs_adverse_obi = float(max_abs_adverse_obi)
        self.sl_pct = float(sl_pct)
        self.tp_pct = float(tp_pct)
        self.max_hold_hours = int(max_hold_hours)
        self.sl_cooldown_hours = float(sl_cooldown_hours)

        self.engine = ShadowPaperEngine(equity_usd=initial_equity_usd, taker_fee_bps=5.0, maker_fee_bps=2.0)
        self.total_trades_closed: int = 0
        self.sl_cooldown_until_ms: dict[str, int] = {}
        self.last_funding_settled_ts: dict[str, int] = {}
        self._filters_cache: dict[str, dict[str, Any]] = {}
        self._funding_interval_cache: dict[str, int] = {}
        self._meta_loaded_ts_ms: int = 0
        self._restore_state()

    def _restore_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if st.get("strategy_version") != "binance_funding_v2":
            return
        self.engine.equity_usd = float(st.get("equity_usd", self.engine.equity_usd))
        self.total_trades_closed = int(st.get("total_trades_closed", 0))
        self.sl_cooldown_until_ms = {str(k): int(v) for k, v in (st.get("sl_cooldown_until_ms") or {}).items()}
        self.last_funding_settled_ts = {str(k): int(v) for k, v in (st.get("last_funding_settled_ts") or {}).items()}
        for sym, d in (st.get("open_positions_detail") or {}).items():
            direction = 1 if str(d.get("direction", "LONG")).upper() == "LONG" else -1
            self.engine.positions[sym] = ShadowPosition(
                symbol=sym,
                direction=direction,
                size_contracts=float(d.get("size_contracts", 0.0)),
                entry_price=float(d.get("entry_price", 0.0)),
                stop_loss_price=float(d.get("stop_loss_price", 0.0)),
                take_profit_price=float(d.get("take_profit_price", 0.0)),
                entry_ts_ms=int(d.get("entry_ts_ms", int(time.time() * 1000))),
                max_hold_ts_ms=int(d.get("max_hold_ts_ms", int(time.time() * 1000) + self.max_hold_hours * 3_600_000)),
                fees_paid_usd=float(d.get("fees_paid_usd", 0.0) or 0.0),
                funding_paid_usd=float(d.get("funding_paid_usd", 0.0) or 0.0),
            )

    def _refresh_exchange_meta(self, cli: httpx.Client, now_ms: int) -> None:
        """Refresca exchangeInfo y fundingInfo cada 6h (filtros + intervalos 1h/4h/8h)."""
        if self._filters_cache and (now_ms - self._meta_loaded_ts_ms) < 6 * 3_600_000:
            return
        ei = cli.get(f"{BINANCE_FAPI_URL}/fapi/v1/exchangeInfo", timeout=15.0)
        ei.raise_for_status()
        self._filters_cache = _extract_symbol_filters(ei.json())
        fi = cli.get(f"{BINANCE_FAPI_URL}/fapi/v1/fundingInfo", timeout=12.0)
        if fi.status_code == 200:
            self._funding_interval_cache = {
                str(x["symbol"]): int(x.get("fundingIntervalHours", 8) or 8)
                for x in (fi.json() or [])
            }
        self._meta_loaded_ts_ms = now_ms

    def _fetch_l2_and_5m(self, cli: httpx.Client, symbol: str) -> tuple[dict[str, float], float, float]:
        dr = cli.get(f"{BINANCE_FAPI_URL}/fapi/v1/depth", params={"symbol": symbol, "limit": 20}, timeout=8.0)
        l2 = _compute_l2_metrics(dr.json()) if dr.status_code == 200 else _compute_l2_metrics({})
        hi_5m = l2["mid"]
        lo_5m = l2["mid"]
        kr = cli.get(f"{BINANCE_FAPI_URL}/fapi/v1/klines", params={"symbol": symbol, "interval": "5m", "limit": 2}, timeout=8.0)
        if kr.status_code == 200:
            rows = kr.json() or []
            if rows:
                hi_5m = max(float(r[2]) for r in rows)
                lo_5m = min(float(r[3]) for r in rows)
        return l2, hi_5m, lo_5m

    def run_cycle(self, now_ts_ms: int | None = None) -> dict[str, Any]:
        ts_ms = now_ts_ms or int(datetime.now(timezone.utc).timestamp() * 1000)
        dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)

        closed_events: list[dict[str, Any]] = []
        opened_events: list[dict[str, Any]] = []
        l2_rejected: list[dict[str, Any]] = []
        anomalies: list[dict[str, Any]] = []
        pm_map: dict[str, dict[str, Any]] = {}

        with httpx.Client(timeout=15.0) as cli:
            self._refresh_exchange_meta(cli, ts_ms)
            t24_raw = cli.get(f"{BINANCE_FAPI_URL}/fapi/v1/ticker/24hr").json()
            vlm_map = {str(x["symbol"]): float(x.get("quoteVolume") or 0.0) for x in t24_raw}
            pm_raw = cli.get(f"{BINANCE_FAPI_URL}/fapi/v1/premiumIndex").json()
            pm_map = {str(x["symbol"]): x for x in pm_raw}

            # 1. Gestionar posiciones abiertas (funding real por intervalo + SL/TP por high/low 5m)
            for sym in list(self.engine.positions.keys()):
                pm = pm_map.get(sym)
                if not pm:
                    continue
                mark = float(pm.get("markPrice") or 0.0)
                if mark <= 0:
                    continue
                fr = float(pm.get("lastFundingRate") or 0.0)
                iv_h = self._funding_interval_cache.get(sym, 8)
                ann = fr * (24.0 / iv_h) * 365.0 * 100.0
                next_ft = int(pm.get("nextFundingTime") or 0)
                # Cobrar/pagar funding cuando cambia nextFundingTime (cierre de periodo exacto)
                prev_ft = self.last_funding_settled_ts.get(sym, 0)
                if prev_ft and next_ft > prev_ft:
                    self.engine.apply_hourly_funding(sym, mark, fr)
                    self.last_funding_settled_ts[sym] = next_ft
                elif not prev_ft and next_ft > 0:
                    self.last_funding_settled_ts[sym] = next_ft

                l2, hi_5m, lo_5m = self._fetch_l2_and_5m(cli, sym)
                pos = self.engine.positions[sym]
                hit_sl = (lo_5m <= pos.stop_loss_price or mark <= pos.stop_loss_price) if pos.direction == 1 else (hi_5m >= pos.stop_loss_price or mark >= pos.stop_loss_price)
                hit_tp = (hi_5m >= pos.take_profit_price or mark >= pos.take_profit_price) if pos.direction == 1 else (lo_5m <= pos.take_profit_price or mark <= pos.take_profit_price)
                expired = ts_ms >= pos.max_hold_ts_ms
                anomaly_gone = (pos.direction == 1 and ann > -10.0) or (pos.direction == -1 and ann < 10.0)

                if hit_sl or hit_tp or expired or anomaly_gone:
                    reason = "STOP_LOSS" if hit_sl else ("TAKE_PROFIT" if hit_tp else ("ANOMALY_NORMALIZED" if anomaly_gone else "MAX_HOLD_36H"))
                    # Precio realista de salida desde libro L2 (best_bid para vender, best_ask para comprar)
                    exit_px = pos.stop_loss_price if hit_sl else (pos.take_profit_price if hit_tp else (l2["best_bid"] if pos.direction == 1 else l2["best_ask"]) or mark)
                    closed_events.append(self.engine.close_position(sym, exit_px, ts_ms, reason, is_maker=(hit_tp and not hit_sl)))
                    self.last_funding_settled_ts.pop(sym, None)
                    if reason == "STOP_LOSS" and self.sl_cooldown_hours > 0.0:
                        self.sl_cooldown_until_ms[sym] = ts_ms + int(self.sl_cooldown_hours * 3_600_000)

            # Limpiar cooldowns vencidos
            self.sl_cooldown_until_ms = {k: v for k, v in self.sl_cooldown_until_ms.items() if v > ts_ms}

            # 2. Escanear los 500+ perpetuos USDT de Binance Futures
            for sym, flt in self._filters_cache.items():
                pm = pm_map.get(sym)
                if not pm:
                    continue
                vlm = vlm_map.get(sym, 0.0)
                if vlm < self.min_day_vlm_usd:
                    continue
                mark = float(pm.get("markPrice") or 0.0)
                idx_px = float(pm.get("indexPrice") or 0.0)
                fr = float(pm.get("lastFundingRate") or 0.0)
                iv_h = self._funding_interval_cache.get(sym, 8)
                ann = fr * (24.0 / iv_h) * 365.0 * 100.0
                if mark <= 0 or abs(ann) < self.min_abs_ann_funding_pct:
                    continue
                basis_bps = ((mark / idx_px) - 1.0) * 10_000.0 if idx_px > 0 else 0.0
                direction = 1 if ann < 0 else -1
                anomalies.append(
                    {
                        "coin": sym,
                        "mark_px": mark,
                        "direction": direction,
                        "signal": "LONG_SQUEEZE" if direction == 1 else "SHORT_CARRY",
                        "funding_rate": fr,
                        "interval_h": iv_h,
                        "ann_funding_pct": round(ann, 1),
                        "basis_bps": round(basis_bps, 2),
                        "day_vlm_m": round(vlm / 1e6, 2),
                        "min_notional": flt["min_notional"],
                        "step_size": flt["step_size"],
                        "tick_size": flt["tick_size"],
                    }
                )
            anomalies.sort(key=lambda x: abs(x["ann_funding_pct"]), reverse=True)

            # 3. Abrir hasta llenar slots con compuerta L2 + filtros exactos Binance + DYN_SIZE
            slots = max(0, self.max_open_positions - len(self.engine.positions))
            if slots > 0 and self.engine.equity_usd >= 75.0:
                for a in anomalies[:20]:
                    if slots <= 0:
                        break
                    sym = a["coin"]
                    if sym in self.engine.positions or self.sl_cooldown_until_ms.get(sym, 0) > ts_ms:
                        continue
                    flt = self._filters_cache[sym]
                    abs_ann = abs(float(a["ann_funding_pct"]))
                    size_mult = min(1.35, max(0.75, abs_ann / 80.0))
                    raw_notional = self.base_alloc_pct * self.engine.equity_usd * size_mult
                    if raw_notional < flt["min_notional"]:
                        l2_rejected.append({"coin": sym, "reason": f"NOTIONAL_BELOW_MIN (${raw_notional:.2f} < ${flt['min_notional']:.2f})"})
                        continue

                    l2, _, _ = self._fetch_l2_and_5m(cli, sym)
                    if l2["spread_bps"] > self.max_spread_bps:
                        l2_rejected.append({"coin": sym, "reason": f"SPREAD_TOO_WIDE ({l2['spread_bps']:.1f} bps)"})
                        continue
                    depth_min = min(l2["bid_usd"], l2["ask_usd"])
                    if depth_min < self.min_l2_depth_usd:
                        l2_rejected.append({"coin": sym, "reason": f"THIN_L2_DEPTH (${depth_min:,.0f})"})
                        continue
                    d = int(a["direction"])
                    if (d == 1 and l2["obi"] < -self.max_abs_adverse_obi) or (d == -1 and l2["obi"] > self.max_abs_adverse_obi):
                        l2_rejected.append({"coin": sym, "reason": f"ADVERSE_L2_OBI ({l2['obi']:+.2f})"})
                        continue

                    # Precio realista de ejecución taker/agresivo desde L2 cuantizado a tickSize
                    raw_px = l2["best_ask"] if d == 1 else l2["best_bid"]
                    fill_px = _quantize_down(raw_px, flt["tick_size"])
                    if fill_px <= 0:
                        continue
                    qty = _quantize_down(raw_notional / fill_px, flt["step_size"])
                    if qty < flt["min_qty"] or (qty * fill_px) < flt["min_notional"]:
                        l2_rejected.append({"coin": sym, "reason": "QTY_BELOW_MIN_AFTER_STEP_ROUND"})
                        continue

                    pos = self.engine.open_position(
                        symbol=sym,
                        direction=d,
                        size_contracts=qty,
                        fill_price=fill_px,
                        stop_loss_pct=self.sl_pct,
                        take_profit_pct=self.tp_pct,
                        ts_ms=ts_ms,
                        holding_max_hours=self.max_hold_hours,
                        is_maker=False,
                    )
                    # Cuantizar SL/TP al tickSize exacto de Binance
                    pos.stop_loss_price = _quantize_down(pos.stop_loss_price, flt["tick_size"])
                    pos.take_profit_price = _quantize_down(pos.take_profit_price, flt["tick_size"])
                    self.last_funding_settled_ts[sym] = int(pm_map[sym].get("nextFundingTime") or 0)
                    opened_events.append(
                        {
                            "symbol": sym,
                            "direction": d,
                            "qty": qty,
                            "fill_price": fill_px,
                            "notional_usd": round(qty * fill_px, 2),
                            "ann_funding_pct": a["ann_funding_pct"],
                            "interval_h": a["interval_h"],
                            "spread_bps": l2["spread_bps"],
                            "obi": l2["obi"],
                            "bid_usd": l2["bid_usd"],
                            "ask_usd": l2["ask_usd"],
                        }
                    )
                    slots -= 1

        self.total_trades_closed += len(closed_events)
        open_pos_detail = {}
        for c, p in self.engine.positions.items():
            mk = float((pm_map.get(c) or {}).get("markPrice") or p.entry_price)
            open_pos_detail[c] = {
                "direction": "LONG" if p.direction == 1 else "SHORT",
                "entry_price": p.entry_price,
                "size_contracts": p.size_contracts,
                "notional_usd": round(p.size_contracts * mk, 2),
                "stop_loss_price": p.stop_loss_price,
                "take_profit_price": p.take_profit_price,
                "entry_ts_ms": p.entry_ts_ms,
                "max_hold_ts_ms": p.max_hold_ts_ms,
                "fees_paid_usd": round(p.fees_paid_usd, 6),
                "funding_paid_usd": round(p.funding_paid_usd, 6),
                "unrealized_pnl_usd": round((mk - p.entry_price) * p.size_contracts * p.direction, 4),
            }

        record = {
            "strategy_id": "funding_extreme_binance",
            "strategy_version": "binance_funding_v2",
            "ts_utc": dt.isoformat(),
            "equity_usd": round(self.engine.equity_usd, 4),
            "peak_equity_usd": round(max(self.engine.equity_usd, 100.0), 4),
            "total_trades_closed": self.total_trades_closed,
            "universe_perps_count": len(self._filters_cache),
            "liquid_perps_count": sum(1 for s in self._filters_cache if vlm_map.get(s, 0.0) >= self.min_day_vlm_usd),
            "anomalies_count": len(anomalies),
            "sl_cooldown_until_ms": self.sl_cooldown_until_ms,
            "last_funding_settled_ts": self.last_funding_settled_ts,
            "open_positions": list(self.engine.positions.keys()),
            "open_positions_detail": open_pos_detail,
            "opened_this_tick": opened_events,
            "closed_this_tick": closed_events,
            "l2_rejected": l2_rejected[:15],
            "watchlist": anomalies[:15],
        }
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)
        return record


def main() -> None:
    p = argparse.ArgumentParser(description="THERMOS S04 v2 Binance Futures Funding + L2 Runner")
    p.add_argument("--once", action="store_true")
    p.add_argument("--interval-sec", type=int, default=180, help="Chequeo cada 3 min por defecto (SL/TP 5m + L2)")
    args = p.parse_args()
    r = BinanceFundingExtremeRunner()
    while True:
        rec = r.run_cycle()
        print(
            f"[{rec['ts_utc']}] S04v2-BN eq=${rec['equity_usd']:.2f} "
            f"perps={rec['universe_perps_count']} liq={rec['liquid_perps_count']} "
            f"anom={rec['anomalies_count']} open={rec['open_positions']}",
            flush=True,
        )
        if args.once:
            break
        time.sleep(max(30, args.interval_sec))


if __name__ == "__main__":
    main()
