"""Runner 24/7 de Fase 2: Shadow OMS en tiempo real sobre Hyperliquid ($50 USDC virtuales)."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import torch

from thermos.data_contract.collectors_whales_macro import HyperliquidWhaleSensor
from thermos.execution.hyperliquid_oms import HyperliquidOMS, OMSConfig, round_price_sigfigs
from thermos.execution.l2_tactical_calibrator import (
    compute_l2_orderbook_imbalance,
    select_calibrated_maker_offset_bps,
)
from thermos.execution.shadow_paper import ShadowPaperEngine, ShadowPosition
from thermos.nlp_sensor.deepseek_radar import (
    DeepSeekNewsRadar,
    NewsClusterAssessment,
    apply_news_shock_and_emotion_modulation,
)
from thermos.nlp_sensor.event_clusterer import NewsEventCluster, cluster_news_events
from thermos.nlp_sensor.news_sources import fetch_all_tier_feeds, fetch_polymarket_signals
from thermos.risk.circuit_breakers import CircuitBreakerMonitor, RiskAccountState
from thermos.rl.live_inference import LiveQRSACv3Brain, fetch_live_15m_tactical_snapshot
from thermos.signals.portfolio_fusion import concentrate_for_min_notional

COINS = ("BTC", "ETH", "SOL")
HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"


def load_dotenv_file(env_path: Path = Path(".env")) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def fetch_hl_live_snapshot(timeout: float = 10.0) -> dict[str, dict[str, Any]]:
    """Obtiene BBO, OBI L2, markPx y funding horario en vivo desde Hyperliquid /info."""
    snap: dict[str, dict[str, Any]] = {}
    with httpx.Client(timeout=timeout) as cli:
        meta_resp = cli.post(HYPERLIQUID_INFO_URL, json={"type": "metaAndAssetCtxs"})
        meta_resp.raise_for_status()
        meta_raw = meta_resp.json()
        universe = meta_raw[0]["universe"]
        ctxs = meta_raw[1]
        ctx_map = {u["name"]: ctx for u, ctx in zip(universe, ctxs)}

        for coin in COINS:
            l2_resp = cli.post(HYPERLIQUID_INFO_URL, json={"type": "l2Book", "coin": coin})
            l2_resp.raise_for_status()
            levels = l2_resp.json().get("levels", [[], []])
            bid0 = float(levels[0][0]["px"]) if levels[0] else 0.0
            ask0 = float(levels[1][0]["px"]) if levels[1] else 0.0
            obi = compute_l2_orderbook_imbalance(levels, depth=5)
            ctx = ctx_map.get(coin, {})
            mark_px = float(ctx.get("markPx", 0.0) or 0.0)
            oracle_px = float(ctx.get("oraclePx", 0.0) or 0.0)
            basis_bps = ((mark_px / oracle_px) - 1.0) * 10_000.0 if (mark_px > 0 and oracle_px > 0) else 0.0

            hl_buy_ratio = 0.5
            try:
                tr_resp = cli.post(HYPERLIQUID_INFO_URL, json={"type": "recentTrades", "coin": coin})
                if tr_resp.status_code == 200:
                    trades = tr_resp.json()
                    b_v = sum(float(t.get("sz", 0.0)) for t in trades if t.get("side") == "B")
                    a_v = sum(float(t.get("sz", 0.0)) for t in trades if t.get("side") == "A")
                    if (b_v + a_v) > 0:
                        hl_buy_ratio = b_v / (b_v + a_v)
            except Exception:
                pass

            snap[coin] = {
                "bid": bid0,
                "ask": ask0,
                "mid": 0.5 * (bid0 + ask0) if (bid0 > 0 and ask0 > 0) else mark_px,
                "obi": round(obi, 4),
                "funding_1h": float(ctx.get("funding", 0.0) or 0.0),
                "open_interest": float(ctx.get("openInterest", 0.0) or 0.0),
                "perp_spot_basis_bps": round(basis_bps, 2),
                "hl_taker_buy_ratio": round(hl_buy_ratio, 4),
            }
    return snap


class Phase2ShadowRunner:
    """Orquestador 15m/24h de Paper Trading con Radar Emocional DeepSeek y Shadow OMS."""

    def __init__(
        self,
        out_dir: Path = Path("artifacts/phase2_shadow"),
        initial_equity_usd: float = 100.0,
        dry_run_llm: bool = False,
        use_live_brain: bool = True,
        ckpt_dir: Path = Path("artifacts/qrsac_v3_run1"),
        realistic_limit_fills: bool = True,
        swing_mode: bool = True,
    ) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.out_dir / "shadow_ledger.jsonl"
        self.state_path = self.out_dir / "state.json"
        self.realistic_limit_fills = bool(realistic_limit_fills)
        self.swing_mode = bool(swing_mode)

        self.engine = ShadowPaperEngine(equity_usd=initial_equity_usd, taker_fee_bps=4.5, maker_fee_bps=1.5)
        self.oms = HyperliquidOMS(OMSConfig(use_schedule_cancel=False, entry_alo_timeout_sec=60, max_ioc_chase_bps=12.0))
        self.risk_state = RiskAccountState(
            peak_equity_usd=initial_equity_usd,
            day_start_equity_usd=initial_equity_usd,
            week_start_equity_usd=initial_equity_usd,
            current_equity_usd=initial_equity_usd,
        )
        self.circuit_breaker = CircuitBreakerMonitor()
        self.radar = DeepSeekNewsRadar(max_daily_calls=120, max_escalator_calls=15)
        self.dry_run_llm = bool(dry_run_llm)
        self.brain: LiveQRSACv3Brain | None = None
        if use_live_brain and ckpt_dir.exists():
            try:
                self.brain = LiveQRSACv3Brain(ckpt_dir=ckpt_dir)
            except Exception:
                self.brain = None

        self.seen_cluster_ids: set[str] = set()
        self.recent_assessments: list[tuple[NewsEventCluster, NewsClusterAssessment]] = []
        self.last_funding_hour: int | None = None
        self.last_rebalance_bar_4h: int | None = None
        self.last_brain_bar_4h: int | None = None
        self.cached_brain_weights: torch.Tensor | None = None
        self.cached_brain_meta: dict[str, Any] = {}
        self.total_trades_closed: int = 0
        self.pending_orders: dict[str, dict[str, Any]] = {}
        self.funding_history_4h: dict[str, list[float]] = {c: [] for c in COINS}
        self._restore_state_from_disk()

    def _restore_state_from_disk(self) -> None:
        """Restaura equity, posiciones abiertas y órdenes Limit pendientes tras un reinicio de la VM."""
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
                max_hold_ts_ms=int(d.get("max_hold_ts_ms", int(time.time() * 1000) + 48 * 3_600_000)),
            )

        for coin, po in (st.get("pending_limit_orders") or {}).items():
            if coin not in self.engine.positions:
                self.pending_orders[coin] = dict(po)

    def _process_pending_orders(
        self,
        snap: dict[str, dict[str, Any]],
        c15: dict[str, dict[str, float]],
        ts_ms: int,
    ) -> list[dict[str, Any]]:
        """Valida fills reales de órdenes Limit ALO contra high/low de vela 15m + fallback IOC <= 12 bps."""
        events: list[dict[str, Any]] = []
        for coin in list(self.pending_orders.keys()):
            po = self.pending_orders.pop(coin)
            if coin in self.engine.positions:
                continue
            direction = int(po["direction"])
            lim_px = float(po["limit_price"])
            sz = float(po["size_contracts"])
            mid = float(snap[coin]["mid"])
            bid = float(snap[coin].get("bid") or mid)
            ask = float(snap[coin].get("ask") or mid)
            bar15 = c15.get(coin, {})
            hi_15 = float(bar15.get("high_15m", mid))
            lo_15 = float(bar15.get("low_15m", mid))

            maker_hit = (lo_15 <= lim_px or ask <= lim_px) if direction == 1 else (hi_15 >= lim_px or bid >= lim_px)
            sl_pct = 0.20 if self.swing_mode else 0.04
            tp_pct = 1.00 if self.swing_mode else 0.08
            max_hold_h = 720 if self.swing_mode else 48
            if maker_hit:
                self.engine.open_position(
                    symbol=coin,
                    direction=direction,
                    size_contracts=sz,
                    fill_price=lim_px,
                    stop_loss_pct=sl_pct,
                    take_profit_pct=tp_pct,
                    ts_ms=ts_ms,
                    holding_max_hours=max_hold_h,
                    is_maker=True,
                )
                events.append({"coin": coin, "status": "FILLED_MAKER", "fill_px": lim_px})
                continue

            exec_px = ask if direction == 1 else bid
            chase_bps = abs(exec_px - lim_px) / max(lim_px, 1e-9) * 10_000.0
            if chase_bps <= self.oms.cfg.max_ioc_chase_bps:
                self.engine.open_position(
                    symbol=coin,
                    direction=direction,
                    size_contracts=sz,
                    fill_price=exec_px,
                    stop_loss_pct=sl_pct,
                    take_profit_pct=tp_pct,
                    ts_ms=ts_ms,
                    holding_max_hours=max_hold_h,
                    is_maker=False,
                )
                events.append({"coin": coin, "status": "FILLED_IOC_TAKER", "fill_px": exec_px, "chase_bps": round(chase_bps, 2)})
            else:
                events.append({"coin": coin, "status": "EXPIRED_UNFILLED", "limit_px": lim_px, "chase_bps": round(chase_bps, 2)})
        return events

    def run_cycle(
        self,
        hl_snap: dict[str, dict[str, Any]] | None = None,
        hl_whales: dict[str, float] | None = None,
        news_clusters: list[NewsEventCluster] | None = None,
        polymarket: list[dict[str, Any]] | None = None,
        strategic_weights: torch.Tensor | None = None,
        now_ts_ms: int | None = None,
        candles_15m: dict[str, dict[str, float]] | None = None,
    ) -> dict[str, Any]:
        ts_ms = now_ts_ms or int(datetime.now(timezone.utc).timestamp() * 1000)
        dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
        cur_hour = ts_ms // 3_600_000
        cur_bar_4h = ts_ms // 14_400_000

        snap = hl_snap if hl_snap is not None else fetch_hl_live_snapshot()
        c15 = candles_15m if candles_15m is not None else (fetch_live_15m_tactical_snapshot() if hl_snap is None else {})
        pending_fill_events = self._process_pending_orders(snap, c15, ts_ms)
        if hl_whales is None:
            try:
                ws = HyperliquidWhaleSensor(timeout=8.0)
                hl_whales = ws.fetch_smart_vault_consensus(top_k=5)
                ws.close()
            except Exception:
                hl_whales = {}

        if news_clusters is None:
            raw_items, _ = fetch_all_tier_feeds(timeout=6.0, max_workers=16)
            news_clusters = cluster_news_events(raw_items, max_clusters=25)
        if polymarket is None:
            polymarket = fetch_polymarket_signals(timeout=6.0)

        new_assessed = 0
        for c in news_clusters[:10]:
            if c.cluster_id in self.seen_cluster_ids:
                continue
            self.seen_cluster_ids.add(c.cluster_id)
            try:
                ass = self.radar.classify_cluster(c, polymarket_context=polymarket, dry_run=self.dry_run_llm)
            except Exception:
                ass = self.radar.classify_cluster(c, polymarket_context=polymarket, dry_run=True)
            self.recent_assessments.append((c, ass))
            new_assessed += 1
        self.recent_assessments = self.recent_assessments[-40:]

        if self.last_funding_hour != cur_hour:
            self.last_funding_hour = cur_hour
            for coin in list(self.engine.positions.keys()):
                mid = snap[coin]["mid"]
                fr = snap[coin]["funding_1h"]
                self.engine.apply_hourly_funding(coin, mid, fr)
                self.funding_history_4h[coin].append(fr * 4.0)
                self.funding_history_4h[coin] = self.funding_history_4h[coin][-6:]

        closed_events: list[dict[str, Any]] = []
        for coin in list(self.engine.positions.keys()):
            pos = self.engine.positions[coin]
            mid = snap[coin]["mid"]
            bar15 = c15.get(coin, {})
            hi_15 = float(bar15.get("high_15m", mid))
            lo_15 = float(bar15.get("low_15m", mid))
            atr_15 = float(bar15.get("atr_15m", 0.0))

            # Resolución pesimista SL-first usando high/low real de la vela 15m + precio actual
            if pos.direction == 1:
                hit_sl = (lo_15 <= pos.stop_loss_price) or (mid <= pos.stop_loss_price)
                hit_tp = (hi_15 >= pos.take_profit_price) or (mid >= pos.take_profit_price)
            else:
                hit_sl = (hi_15 >= pos.stop_loss_price) or (mid >= pos.stop_loss_price)
                hit_tp = (lo_15 <= pos.take_profit_price) or (mid <= pos.take_profit_price)

            bleed = self.oms.should_trigger_funding_bleed_exit(
                self.funding_history_4h[coin], is_long=(pos.direction == 1)
            )
            expired_hold = ts_ms >= pos.max_hold_ts_ms
            if hit_sl or hit_tp or bleed or expired_hold:
                reason = (
                    "STOP_LOSS"
                    if hit_sl
                    else ("TAKE_PROFIT" if hit_tp else ("FUNDING_BLEED" if bleed else "MAX_HOLD_48H"))
                )
                exit_px = pos.stop_loss_price if hit_sl else (pos.take_profit_price if hit_tp else mid)
                closed_events.append(self.engine.close_position(coin, exit_px, ts_ms, reason, is_maker=(hit_tp and not hit_sl)))
            # Sin trailing stop estrecho (1.5x ATR demostró destruir retorno de $132 a $90 por mechas 1h)

        if strategic_weights is not None:
            w_base = strategic_weights
            brain_meta = {"source": "explicit_override"}
        elif self.brain is not None:
            if self.last_brain_bar_4h != cur_bar_4h or self.cached_brain_weights is None:
                try:
                    cur_w = [
                        (self.engine.positions[c].size_contracts * self.engine.positions[c].entry_price * self.engine.positions[c].direction)
                        / max(self.engine.equity_usd, 1e-6)
                        if c in self.engine.positions
                        else 0.0
                        for c in COINS
                    ]
                    peak = max(self.risk_state.peak_equity_usd, self.engine.equity_usd, 1e-6)
                    cur_dd = max(0.0, (peak - self.engine.equity_usd) / peak)
                    w_pred, b_meta = self.brain.predict_weights(
                        current_weights=cur_w,
                        equity_usd=self.engine.equity_usd,
                        current_dd=cur_dd,
                        hl_whales=hl_whales,
                    )
                    self.cached_brain_weights = w_pred
                    self.cached_brain_meta = b_meta
                    self.last_brain_bar_4h = cur_bar_4h
                except Exception as exc:
                    self.cached_brain_meta = {"error": str(exc)}
            w_base = self.cached_brain_weights if self.cached_brain_weights is not None else torch.zeros((1, 3), dtype=torch.float32)
            brain_meta = self.cached_brain_meta
        else:
            w_base = torch.zeros((1, 3), dtype=torch.float32)
            brain_meta = {"source": "disabled"}

        w_mod, news_meta = apply_news_shock_and_emotion_modulation(w_base, self.recent_assessments, now_ts_ms=ts_ms)
        if news_meta["shock_triggered"]:
            for idx, coin in enumerate(COINS):
                if coin in self.engine.positions and float(w_mod[0, idx].item()) == 0.0:
                    closed_events.append(
                        self.engine.close_position(coin, snap[coin]["mid"], ts_ms, "NEWS_SHOCK_SHIELD", is_maker=False)
                    )

        self.total_trades_closed += len(closed_events)
        rebalance_plans: list[dict[str, Any]] = []
        if (self.last_rebalance_bar_4h != cur_bar_4h) or (strategic_weights is not None):
            self.last_rebalance_bar_4h = cur_bar_4h
            min_w = min(0.50, 10.50 / max(self.engine.equity_usd, 1e-6))
            w_conc = concentrate_for_min_notional(w_mod, min_notional_weight=min_w, max_single_weight=1.5)
            self.risk_state.current_equity_usd = self.engine.equity_usd
            self.risk_state.peak_equity_usd = max(self.risk_state.peak_equity_usd, self.engine.equity_usd)
            can_trade, _ = self.circuit_breaker.check_account(self.risk_state)
            if brain_meta.get("macro_blackout"):
                can_trade = False
            # En modo Swing (configuración +26.8%/año), cierra cuando el Orquestador gira dirección o vuelve a 0
            if self.swing_mode:
                for coin in list(self.engine.positions.keys()):
                    idx_c = COINS.index(coin)
                    target_w = float(w_conc[0, idx_c].item())
                    new_dir = 1 if target_w >= min_w else (-1 if target_w <= -min_w else 0)
                    if new_dir != self.engine.positions[coin].direction:
                        closed_events.append(
                            self.engine.close_position(coin, snap[coin]["mid"], ts_ms, "ORCHESTRATOR_FLIP", is_maker=True)
                        )
            for idx, coin in enumerate(COINS):
                w_i = float(w_conc[0, idx].item())
                notional = abs(w_i) * self.engine.equity_usd
                if abs(w_i) < min_w or notional < 10.50 or not can_trade:
                    continue
                if coin in self.engine.positions:
                    continue
                is_buy = w_i > 0.0
                mid = snap[coin]["mid"]
                if mid <= 0:
                    continue
                hl_tbr = float(snap[coin].get("hl_taker_buy_ratio", 0.5))
                vol_imb_15 = 0.5 * float(c15.get(coin, {}).get("vol_imb_15m", 0.0)) + 0.5 * (2.0 * hl_tbr - 1.0)
                off_bps = select_calibrated_maker_offset_bps(is_buy=is_buy, volume_imbalance=vol_imb_15, l2_obi=snap[coin]["obi"])
                lim_px = round_price_sigfigs(mid * (1.0 - off_bps / 10_000.0) if is_buy else mid * (1.0 + off_bps / 10_000.0))
                sl_pct = 0.20 if self.swing_mode else 0.04
                tp_pct = 1.00 if self.swing_mode else 0.08
                max_hold_h = 720 if self.swing_mode else 48
                sl_px = round_price_sigfigs(lim_px * ((1.0 - sl_pct) if is_buy else (1.0 + sl_pct)))
                tp_px = round_price_sigfigs(lim_px * ((1.0 + tp_pct) if is_buy else (1.0 - tp_pct)))
                sz = round(notional / lim_px, 4)
                plan = self.oms.build_maker_first_rebalance_plan(
                    coin=coin,
                    is_buy=is_buy,
                    size=sz,
                    best_bid=snap[coin]["bid"] or mid,
                    best_ask=snap[coin]["ask"] or mid,
                    stop_loss_px=sl_px,
                    take_profit_px=tp_px,
                )
                rebalance_plans.append({"coin": coin, "weight": round(w_i, 4), "notional_usd": round(notional, 2), "offset_bps": off_bps, "plan": plan})
                if self.realistic_limit_fills:
                    self.pending_orders[coin] = {
                        "coin": coin,
                        "direction": 1 if is_buy else -1,
                        "size_contracts": sz,
                        "limit_price": lim_px,
                        "notional_usd": round(notional, 2),
                        "created_ts_ms": ts_ms,
                    }
                else:
                    self.engine.open_position(
                        symbol=coin,
                        direction=1 if is_buy else -1,
                        size_contracts=sz,
                        fill_price=lim_px,
                        stop_loss_pct=sl_pct,
                        take_profit_pct=tp_pct,
                        ts_ms=ts_ms,
                        holding_max_hours=max_hold_h,
                        is_maker=True,
                    )

        open_positions_detail = {
            c: {
                "direction": "LONG" if p.direction == 1 else "SHORT",
                "entry_price": round(p.entry_price, 4),
                "size_contracts": round(p.size_contracts, 4),
                "notional_usd": round(p.size_contracts * snap[c]["mid"], 2),
                "stop_loss_price": round(p.stop_loss_price, 4),
                "take_profit_price": round(p.take_profit_price, 4),
                "entry_ts_ms": p.entry_ts_ms,
                "max_hold_ts_ms": p.max_hold_ts_ms,
                "unrealized_pnl_usd": round((snap[c]["mid"] - p.entry_price) * p.size_contracts * p.direction, 4),
            }
            for c, p in self.engine.positions.items()
        }
        recent_news_summary = [
            {
                "title": c.canonical_title[:110],
                "tier_min": c.tier_min,
                "sources": c.source_count,
                "severity": ass.severity,
                "regime": ass.emotion_regime,
                "btc_dir": ass.direction_btc,
                "model": ass.model_used,
                "reasoning": ass.reasoning[:140],
            }
            for c, ass in self.recent_assessments[-10:][::-1]
        ]
        record = {
            "ts_utc": dt.isoformat(),
            "equity_usd": round(self.engine.equity_usd, 4),
            "peak_equity_usd": round(self.risk_state.peak_equity_usd, 4),
            "total_trades_closed": self.total_trades_closed,
            "open_positions": list(self.engine.positions.keys()),
            "open_positions_detail": open_positions_detail,
            "pending_limit_orders": self.pending_orders,
            "pending_fill_events": pending_fill_events,
            "closed_this_tick": closed_events,
            "new_news_assessed": new_assessed,
            "llm_provider": self.radar.provider,
            "gemini_screener_calls": self.radar.calls_today,
            "gemini_escalator_calls": self.radar.escalator_calls_today,
            "deepseek_calls_today": self.radar.calls_today,
            "news_meta": news_meta,
            "recent_news": recent_news_summary,
            "brain_meta": brain_meta,
            "tactical_15m": c15,
            "hl_whales_btc_eth_sol": {k: round(hl_whales.get(k, 0.0), 3) for k in COINS},
            "rebalance_plans_count": len(rebalance_plans),
            "l2_snapshot": snap,
        }
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        tmp_state = self.state_path.with_suffix(".json.tmp")
        tmp_state.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(tmp_state, self.state_path)
        return record


def main() -> None:
    load_dotenv_file()
    p = argparse.ArgumentParser(description="THERMOS Fase 2 Shadow OMS Live Runner")
    p.add_argument("--once", action="store_true", help="Ejecuta un ciclo completo y termina.")
    p.add_argument("--interval-sec", type=int, default=900, help="Intervalo en segundos (default 900 = 15m).")
    p.add_argument("--dry-run-llm", action="store_true", help="Usa heurística local en vez de llamar a DeepSeek.")
    args = p.parse_args()

    runner = Phase2ShadowRunner(dry_run_llm=args.dry_run_llm)
    while True:
        rec = runner.run_cycle()
        print(
            f"[{rec['ts_utc']}] eq=${rec['equity_usd']:.2f} pos={rec['open_positions']} "
            f"llm={rec['llm_provider']}({rec['gemini_screener_calls']}/120,esc={rec['gemini_escalator_calls']}/15) "
            f"shock={rec['news_meta']['shock_triggered']} hl_whales={rec['hl_whales_btc_eth_sol']}",
            flush=True,
        )
        if args.once:
            break
        time.sleep(max(30, args.interval_sec))
