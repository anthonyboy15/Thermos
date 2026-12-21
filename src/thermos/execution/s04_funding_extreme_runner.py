"""Estrategia S04: Anomalías de Funding / Basis Extremo en los 235 perpetuos de Hyperliquid."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from thermos.execution.shadow_paper import ShadowPaperEngine, ShadowPosition

HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"


def scan_extreme_funding_anomalies(
    meta_and_ctxs: list[Any],
    min_day_vlm_usd: float = 3_000_000.0,
    min_oi_usd: float = 1_000_000.0,
    min_abs_ann_funding_pct: float = 45.0,
    top_k: int = 12,
) -> list[dict[str, Any]]:
    """Detecta desequilibrios extremos de funding (|ann| >= 45%/año) con liquidez verificada."""
    u, ctxs = meta_and_ctxs[0]["universe"], meta_and_ctxs[1]
    out: list[dict[str, Any]] = []
    for meta, ctx in zip(u, ctxs):
        coin = str(meta.get("name", ""))
        mark = float(ctx.get("markPx", 0.0) or 0.0)
        oracle = float(ctx.get("oraclePx", 0.0) or 0.0)
        vlm = float(ctx.get("dayNtlVlm", 0.0) or 0.0)
        oi_usd = float(ctx.get("openInterest", 0.0) or 0.0) * mark
        f1h = float(ctx.get("funding", 0.0) or 0.0)
        ann = f1h * 24.0 * 365.0 * 100.0
        if mark <= 0 or vlm < min_day_vlm_usd or oi_usd < min_oi_usd:
            continue
        if abs(ann) < min_abs_ann_funding_pct:
            continue
        basis_bps = ((mark / oracle) - 1.0) * 10_000.0 if oracle > 0 else 0.0
        # Funding muy negativo -> Shorts saturados pagando -> LONG squeeze + cobra funding
        # Funding muy positivo -> Longs saturados pagando -> SHORT fade + cobra funding
        direction = 1 if ann < 0 else -1
        out.append(
            {
                "coin": coin,
                "mark_px": mark,
                "direction": direction,
                "signal": "LONG_SQUEEZE" if direction == 1 else "SHORT_CARRY",
                "funding_1h": f1h,
                "ann_funding_pct": round(ann, 1),
                "basis_bps": round(basis_bps, 2),
                "day_vlm_m": round(vlm / 1e6, 2),
                "oi_m": round(oi_usd / 1e6, 2),
            }
        )
    out.sort(key=lambda x: abs(x["ann_funding_pct"]), reverse=True)
    return out[:top_k]


class FundingExtremeShadowRunner:
    """Runner 24/7 para S04: Cobra funding extremo y aprovecha squeezes (SL 6%, TP 12%, max 36h)."""

    def __init__(
        self,
        out_dir: Path = Path("artifacts/strategies/funding_extreme"),
        initial_equity_usd: float = 100.0,
        max_open_positions: int = 2,
        sl_cooldown_hours: float = 12.0,
    ) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.out_dir / "shadow_ledger.jsonl"
        self.state_path = self.out_dir / "state.json"
        self.max_open_positions = int(max_open_positions)
        self.sl_cooldown_hours = float(sl_cooldown_hours)

        self.engine = ShadowPaperEngine(equity_usd=initial_equity_usd, taker_fee_bps=4.5, maker_fee_bps=1.5)
        self.last_funding_hour: int | None = None
        self.total_trades_closed: int = 0
        self.sl_cooldown_until_ms: dict[str, int] = {}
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
        self.sl_cooldown_until_ms = {
            str(k): int(v) for k, v in (st.get("sl_cooldown_until_ms") or {}).items()
        }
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
                max_hold_ts_ms=int(d.get("max_hold_ts_ms", int(time.time() * 1000) + 36 * 3_600_000)),
            )

    def run_cycle(
        self,
        meta_raw: list[Any] | None = None,
        now_ts_ms: int | None = None,
    ) -> dict[str, Any]:
        ts_ms = now_ts_ms or int(datetime.now(timezone.utc).timestamp() * 1000)
        dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
        cur_hour = ts_ms // 3_600_000

        if meta_raw is None:
            with httpx.Client(timeout=12.0) as cli:
                mr = cli.post(HYPERLIQUID_INFO_URL, json={"type": "metaAndAssetCtxs"})
                mr.raise_for_status()
                meta_raw = mr.json()

        u, ctxs = meta_raw[0]["universe"], meta_raw[1]
        snap = {
            str(m["name"]): {
                "mid": float(c.get("markPx", 0.0) or 0.0),
                "funding_1h": float(c.get("funding", 0.0) or 0.0),
            }
            for m, c in zip(u, ctxs)
        }

        # 1. Cobrar/pagar funding horario real
        if self.last_funding_hour != cur_hour:
            self.last_funding_hour = cur_hour
            for coin in list(self.engine.positions.keys()):
                if coin in snap and snap[coin]["mid"] > 0:
                    self.engine.apply_hourly_funding(coin, snap[coin]["mid"], snap[coin]["funding_1h"])

        # 2. Gestionar salidas: SL 6%, TP 12%, 36h, o desaparición de la anomalía (|ann| < 10%)
        closed_events: list[dict[str, Any]] = []
        for coin in list(self.engine.positions.keys()):
            if coin not in snap or snap[coin]["mid"] <= 0:
                continue
            pos = self.engine.positions[coin]
            mid = snap[coin]["mid"]
            ann = snap[coin]["funding_1h"] * 24.0 * 365.0 * 100.0
            hit_sl = (mid <= pos.stop_loss_price) if pos.direction == 1 else (mid >= pos.stop_loss_price)
            hit_tp = (mid >= pos.take_profit_price) if pos.direction == 1 else (mid <= pos.take_profit_price)
            expired = ts_ms >= pos.max_hold_ts_ms
            anomaly_gone = (pos.direction == 1 and ann > -10.0) or (pos.direction == -1 and ann < 10.0)
            if hit_sl or hit_tp or expired or anomaly_gone:
                reason = "STOP_LOSS" if hit_sl else ("TAKE_PROFIT" if hit_tp else ("ANOMALY_NORMALIZED" if anomaly_gone else "MAX_HOLD_36H"))
                closed_events.append(self.engine.close_position(coin, mid, ts_ms, reason, is_maker=(hit_tp and not hit_sl)))
                if reason == "STOP_LOSS" and self.sl_cooldown_hours > 0.0:
                    self.sl_cooldown_until_ms[coin] = ts_ms + int(self.sl_cooldown_hours * 3_600_000)

        # Limpiar cooldowns expirados
        self.sl_cooldown_until_ms = {k: v for k, v in self.sl_cooldown_until_ms.items() if v > ts_ms}

        # 3. Buscar nuevas anomalías extremas (2_2SLOTS_+DYNSIZE: +64.24%, DD 7.83%, PF 2.25)
        anomalies = scan_extreme_funding_anomalies(meta_raw)
        slots = max(0, self.max_open_positions - len(self.engine.positions))
        if slots > 0 and self.engine.equity_usd >= 75.0:
            for a in anomalies:
                if slots <= 0:
                    break
                coin = a["coin"]
                if coin in self.engine.positions or self.sl_cooldown_until_ms.get(coin, 0) > ts_ms:
                    continue
                px = a["mark_px"]
                if px <= 0:
                    continue
                abs_ann = abs(float(a.get("ann_funding_pct", 0.0)))
                size_mult = min(1.35, max(0.75, abs_ann / 80.0))
                notional = max(10.8, round(0.18 * self.engine.equity_usd * size_mult, 2))
                sz = round(notional / px, 4)
                self.engine.open_position(
                    symbol=coin, direction=a["direction"], size_contracts=sz, fill_price=px,
                    stop_loss_pct=0.06, take_profit_pct=0.12, ts_ms=ts_ms, holding_max_hours=36, is_maker=True,
                )
                slots -= 1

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
            "strategy_id": "funding_extreme",
            "ts_utc": dt.isoformat(),
            "equity_usd": round(self.engine.equity_usd, 4),
            "peak_equity_usd": round(max(self.engine.equity_usd, 100.0), 4),
            "total_trades_closed": self.total_trades_closed,
            "sl_cooldown_until_ms": self.sl_cooldown_until_ms,
            "open_positions": list(self.engine.positions.keys()),
            "open_positions_detail": open_pos_detail,
            "closed_this_tick": closed_events,
            "watchlist": anomalies[:12],
        }
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)
        return record


def main() -> None:
    p = argparse.ArgumentParser(description="THERMOS S04 Extreme Funding Shadow Runner")
    p.add_argument("--once", action="store_true")
    p.add_argument("--interval-sec", type=int, default=900)
    args = p.parse_args()
    r = FundingExtremeShadowRunner()
    while True:
        rec = r.run_cycle()
        print(f"[{rec['ts_utc']}] S04 eq=${rec['equity_usd']:.2f} pos={rec['open_positions']} anomalies={len(rec['watchlist'])}", flush=True)
        if args.once:
            break
        time.sleep(max(30, args.interval_sec))


if __name__ == "__main__":
    main()
