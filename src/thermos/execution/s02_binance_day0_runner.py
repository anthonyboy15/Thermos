"""Runner 24/7 para S02: Lanzamientos Día-0 de Binance (F3_RED_DAY1_ONLY, SL 35%, TP 50%, 30d).

Usa `https://data-api.binance.vision/api/v3/...` (HTTP 200 desde Oracle Ashburn, sin bloqueo US).
"""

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

BINANCE_VISION_URL = "https://data-api.binance.vision/api/v3"
IGNORE_STABLES = {"USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "BUSDUSDT", "USDPUSDT", "DAIUSDT", "EURUSDT", "TRYUSDT", "BRLUSDT", "AEURUSDT", "USD1USDT"}


class BinanceDay0ShadowRunner:
    """Detecta nuevos lanzamientos USDT en Binance y aplica F3_RED_DAY1_ONLY en Paper Trading."""

    def __init__(
        self,
        out_dir: Path = Path("artifacts/strategies/meme_blowoff"),
        initial_equity_usd: float = 100.0,
        alloc_pct: float = 0.05,
        max_open_positions: int = 10,
        sl_pct: float = 0.35,
        tp_pct: float = 0.50,
        max_hold_hours: int = 720,
        funding_drag_8h: float = 0.0002,  # Proxy conservador ~ -0.62%/30d (media real 515 lanzamientos)
    ) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.out_dir / "shadow_ledger.jsonl"
        self.state_path = self.out_dir / "state.json"

        self.alloc_pct = float(alloc_pct)
        self.max_open_positions = int(max_open_positions)
        self.sl_pct = float(sl_pct)
        self.tp_pct = float(tp_pct)
        self.max_hold_hours = int(max_hold_hours)
        self.funding_drag_8h = float(funding_drag_8h)

        self.engine = ShadowPaperEngine(equity_usd=initial_equity_usd, taker_fee_bps=5.0, maker_fee_bps=2.0)
        self.known_symbols: set[str] = set()
        self.pending_watch: dict[str, dict[str, Any]] = {}
        self.evaluated_symbols: dict[str, str] = {}
        self.total_trades_closed: int = 0
        self.last_funding_8h_bucket: int | None = None
        self.cum_funding_paid_pct: dict[str, float] = {}
        self._restore_state()

    def _restore_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return
        # Si el state previo era de la antigua S02 Hyperliquid meme_blowoff, empezar limpio en $100
        if st.get("strategy_version") != "binance_day0_f3_v1":
            return
        self.engine.equity_usd = float(st.get("equity_usd", self.engine.equity_usd))
        self.total_trades_closed = int(st.get("total_trades_closed", 0))
        self.known_symbols = set(st.get("known_symbols") or [])
        self.pending_watch = dict(st.get("pending_watch") or {})
        self.evaluated_symbols = dict(st.get("evaluated_symbols") or {})
        self.cum_funding_paid_pct = {k: float(v) for k, v in (st.get("cum_funding_paid_pct") or {}).items()}
        self.last_funding_8h_bucket = st.get("last_funding_8h_bucket")
        for sym, d in (st.get("open_positions_detail") or {}).items():
            self.engine.positions[sym] = ShadowPosition(
                symbol=sym,
                direction=-1,
                size_contracts=float(d.get("size_contracts", 0.0)),
                entry_price=float(d.get("entry_price", 0.0)),
                stop_loss_price=float(d.get("stop_loss_price", 0.0)),
                take_profit_price=float(d.get("take_profit_price", 0.0)),
                entry_ts_ms=int(d.get("entry_ts_ms", int(time.time() * 1000))),
                max_hold_ts_ms=int(d.get("max_hold_ts_ms", int(time.time() * 1000) + self.max_hold_hours * 3_600_000)),
            )

    def _fetch_usdt_symbols(self, cli: httpx.Client) -> set[str]:
        r = cli.get(f"{BINANCE_VISION_URL}/exchangeInfo", timeout=15.0)
        r.raise_for_status()
        data = r.json()
        out: set[str] = set()
        for s in data.get("symbols") or []:
            sym = str(s.get("symbol", ""))
            if s.get("status") == "TRADING" and s.get("quoteAsset") == "USDT" and sym not in IGNORE_STABLES:
                if not sym.endswith(("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT")):
                    out.add(sym)
        return out

    def _fetch_1h_klines(self, cli: httpx.Client, symbol: str, limit: int = 30) -> list[list[Any]]:
        r = cli.get(f"{BINANCE_VISION_URL}/klines", params={"symbol": symbol, "interval": "1h", "limit": limit}, timeout=12.0)
        if r.status_code != 200:
            return []
        return r.json()

    def run_cycle(self, now_ts_ms: int | None = None) -> dict[str, Any]:
        ts_ms = now_ts_ms or int(datetime.now(timezone.utc).timestamp() * 1000)
        dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
        bucket_8h = ts_ms // (8 * 3_600_000)

        closed_events: list[dict[str, Any]] = []
        opened_events: list[dict[str, Any]] = []
        new_listings_detected: list[str] = []
        px_map: dict[str, float] = {}

        with httpx.Client(timeout=15.0) as cli:
            live_syms = self._fetch_usdt_symbols(cli)

            # Primer arranque: inicializar universo conocido (no tomar monedas viejas)
            if not self.known_symbols:
                self.known_symbols = set(live_syms)
            else:
                fresh = sorted(live_syms - self.known_symbols)
                for sym in fresh:
                    self.known_symbols.add(sym)
                    self.pending_watch[sym] = {
                        "first_seen_ts_ms": ts_ms,
                        "first_seen_utc": dt.isoformat(),
                        "p0": None,
                        "listed_ts_ms": None,
                    }
                    new_listings_detected.append(sym)

            # 1. Gestionar posiciones abiertas (SL 35%, TP 50%, 30d, FUNDING_BLEED -8%)
            for sym in list(self.engine.positions.keys()):
                kl = self._fetch_1h_klines(cli, sym, limit=3)
                if not kl:
                    continue
                last = kl[-2] if len(kl) >= 2 else kl[-1]
                cur = kl[-1]
                hi = max(float(last[2]), float(cur[2]))
                lo = min(float(last[3]), float(cur[3]))
                mid = float(cur[4])
                px_map[sym] = mid
                pos = self.engine.positions[sym]

                if self.last_funding_8h_bucket != bucket_8h:
                    # Drag conservador simulado 8h sobre margen aislado
                    drag_usd = pos.size_contracts * mid * self.funding_drag_8h
                    self.engine.equity_usd -= drag_usd
                    self.cum_funding_paid_pct[sym] = self.cum_funding_paid_pct.get(sym, 0.0) + self.funding_drag_8h * 100.0

                hit_sl = hi >= pos.stop_loss_price
                hit_tp = lo <= pos.take_profit_price
                bleed = self.cum_funding_paid_pct.get(sym, 0.0) >= 8.0
                expired = ts_ms >= pos.max_hold_ts_ms
                if hit_sl or hit_tp or bleed or expired:
                    reason = "STOP_LOSS" if hit_sl else ("TAKE_PROFIT" if hit_tp else ("FUNDING_BLEED" if bleed else "MAX_HOLD_30D"))
                    exit_px = pos.stop_loss_price if hit_sl else (pos.take_profit_price if hit_tp else mid)
                    closed_events.append(self.engine.close_position(sym, exit_px, ts_ms, reason, is_maker=(hit_tp and not hit_sl)))
                    self.cum_funding_paid_pct.pop(sym, None)

            if self.last_funding_8h_bucket != bucket_8h:
                self.last_funding_8h_bucket = bucket_8h

            # 2. Evaluar nuevos lanzamientos pendientes cuando cumplen >= 24h desde su primera vela 1h
            for sym in list(self.pending_watch.keys()):
                info = self.pending_watch[sym]
                kl = self._fetch_1h_klines(cli, sym, limit=30)
                if not kl:
                    continue
                if info.get("p0") is None:
                    info["p0"] = float(kl[0][4])  # cierre de la primera hora
                    info["listed_ts_ms"] = int(kl[0][0])
                p0 = float(info["p0"])
                mid = float(kl[-1][4])
                px_map[sym] = mid
                hours_elapsed = (ts_ms - int(info["listed_ts_ms"])) / 3_600_000.0
                info["hours_elapsed"] = round(hours_elapsed, 1)
                info["ret_since_h1_pct"] = round(((mid / max(p0, 1e-9)) - 1.0) * 100.0, 2)

                if hours_elapsed >= 24.0:
                    ret_24h = (mid / max(p0, 1e-9)) - 1.0
                    if ret_24h < 0.0 and len(self.engine.positions) < self.max_open_positions and self.engine.equity_usd >= 60.0:
                        notional = max(5.0, round(self.alloc_pct * self.engine.equity_usd, 2))
                        sz = round(notional / mid, 6)
                        self.engine.open_position(
                            symbol=sym,
                            direction=-1,
                            size_contracts=sz,
                            fill_price=mid,
                            stop_loss_pct=self.sl_pct,
                            take_profit_pct=self.tp_pct,
                            ts_ms=ts_ms,
                            holding_max_hours=self.max_hold_hours,
                            is_maker=False,
                        )
                        self.cum_funding_paid_pct[sym] = 0.0
                        self.evaluated_symbols[sym] = f"SHORT_OPENED ({ret_24h*100:+.2f}%)"
                        opened_events.append({"symbol": sym, "ret_24h_pct": round(ret_24h * 100.0, 2), "entry_price": mid, "notional_usd": notional})
                    else:
                        tag = "SKIPPED_GREEN_DAY1" if ret_24h >= 0.0 else "SKIPPED_MAX_SLOTS"
                        self.evaluated_symbols[sym] = f"{tag} ({ret_24h*100:+.2f}%)"
                    self.pending_watch.pop(sym, None)

        self.total_trades_closed += len(closed_events)
        open_pos_detail = {
            c: {
                "direction": "SHORT",
                "entry_price": round(p.entry_price, 6),
                "size_contracts": round(p.size_contracts, 6),
                "notional_usd": round(p.size_contracts * px_map.get(c, p.entry_price), 2),
                "stop_loss_price": round(p.stop_loss_price, 6),
                "take_profit_price": round(p.take_profit_price, 6),
                "entry_ts_ms": p.entry_ts_ms,
                "max_hold_ts_ms": p.max_hold_ts_ms,
                "unrealized_pnl_usd": round((px_map.get(c, p.entry_price) - p.entry_price) * p.size_contracts * p.direction, 4),
            }
            for c, p in self.engine.positions.items()
        }
        watchlist = [
            {
                "coin": sym,
                "phase": "WAITING_24H",
                "ret_24h_pct": info.get("ret_since_h1_pct", 0.0),
                "hours_elapsed": info.get("hours_elapsed", 0.0),
                "p0": info.get("p0"),
                "first_seen_utc": info.get("first_seen_utc"),
            }
            for sym, info in self.pending_watch.items()
        ]
        record = {
            "strategy_id": "meme_blowoff",
            "strategy_version": "binance_day0_f3_v1",
            "ts_utc": dt.isoformat(),
            "equity_usd": round(self.engine.equity_usd, 4),
            "peak_equity_usd": round(max(self.engine.equity_usd, 100.0), 4),
            "total_trades_closed": self.total_trades_closed,
            "known_symbols_count": len(self.known_symbols),
            "known_symbols": sorted(self.known_symbols),
            "pending_watch": self.pending_watch,
            "evaluated_symbols": dict(list(self.evaluated_symbols.items())[-30:]),
            "cum_funding_paid_pct": self.cum_funding_paid_pct,
            "last_funding_8h_bucket": self.last_funding_8h_bucket,
            "open_positions": list(self.engine.positions.keys()),
            "open_positions_detail": open_pos_detail,
            "closed_this_tick": closed_events,
            "opened_this_tick": opened_events,
            "new_listings_detected": new_listings_detected,
            "watchlist": watchlist,
        }
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            # No volcar los 400+ símbolos en cada línea del ledger para ahorrar disco
            slim = {k: v for k, v in record.items() if k != "known_symbols"}
            fh.write(json.dumps(slim) + "\n")
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)
        return record


def main() -> None:
    p = argparse.ArgumentParser(description="THERMOS S02 Binance Day-0 Shadow Runner")
    p.add_argument("--once", action="store_true")
    p.add_argument("--interval-sec", type=int, default=1800)
    args = p.parse_args()
    r = BinanceDay0ShadowRunner()
    while True:
        rec = r.run_cycle()
        print(
            f"[{rec['ts_utc']}] S02-DAY0 eq=${rec['equity_usd']:.2f} "
            f"known={rec['known_symbols_count']} pending={len(rec['pending_watch'])} "
            f"open={rec['open_positions']}",
            flush=True,
        )
        if args.once:
            break
        time.sleep(max(60, args.interval_sec))


if __name__ == "__main__":
    main()
