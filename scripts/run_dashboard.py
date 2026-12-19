"""Dashboard web multi-estrategia (panel lateral PAPER vs LIVE) para monitorear THERMOS 24/7."""

from __future__ import annotations

import argparse
import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

DEFAULT_DATA_DIR = Path("artifacts/phase2_shadow")
DEFAULT_REGISTRY_PATH = Path("configs/strategies_registry.json")


def load_strategies_registry(registry_path: Path = DEFAULT_REGISTRY_PATH) -> list[dict[str, Any]]:
    if registry_path.exists():
        try:
            data = json.loads(registry_path.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except Exception:
            pass
    return [
        {
            "id": "core_rl",
            "name": "S01 — Core RL (BTC/ETH/SOL)",
            "mode": "PAPER",
            "initial_equity_usd": 50.0,
            "data_dir": str(DEFAULT_DATA_DIR),
            "description": "QR-SAC v3 + LightGBM + Escudo BTC + Radar Gemini",
        }
    ]


def load_dashboard_payload(data_dir: Path = DEFAULT_DATA_DIR, max_history: int = 200) -> dict[str, Any]:
    state_path = data_dir / "state.json"
    ledger_path = data_dir / "shadow_ledger.jsonl"

    state: dict[str, Any] = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            state = {}

    history: list[dict[str, Any]] = []
    closed_trades: list[dict[str, Any]] = []
    if ledger_path.exists():
        try:
            lines = ledger_path.read_text(encoding="utf-8").splitlines()
            for raw in lines[-max_history:]:
                if not raw.strip():
                    continue
                rec = json.loads(raw)
                history.append({"ts": rec.get("ts_utc", ""), "eq": float(rec.get("equity_usd", 50.0))})
                for ev in rec.get("closed_this_tick", []):
                    closed_trades.append(ev)
        except Exception:
            pass

    return {
        "state": state,
        "history": history,
        "closed_trades": closed_trades[-30:][::-1],
        "total_cycles": len(history),
    }


def _svg_equity_chart(history: list[dict[str, Any]], initial_eq: float = 50.0) -> str:
    if len(history) < 2:
        eq = history[0]["eq"] if history else initial_eq
        return (
            f'<svg viewBox="0 0 640 160" style="width:100%;height:160px;background:#0b1220;border-radius:10px">'
            f'<line x1="20" y1="80" x2="620" y2="80" stroke="#38bdf8" stroke-width="2" stroke-dasharray="4 4"/>'
            f'<text x="320" y="65" fill="#94a3b8" text-anchor="middle" font-size="13">Esperando más ciclos (Equity actual: ${eq:.2f})</text>'
            f'</svg>'
        )
    vals = [p["eq"] for p in history]
    mn, mx = min(vals), max(vals)
    span = max(mx - mn, 0.25)
    lo, hi = mn - span * 0.1, mx + span * 0.1
    w, h, pad = 640, 160, 18
    pts = []
    for i, v in enumerate(vals):
        x = pad + (i / (len(vals) - 1)) * (w - 2 * pad)
        y = h - pad - ((v - lo) / max(hi - lo, 1e-6)) * (h - 2 * pad)
        pts.append(f"{x:.1f},{y:.1f}")
    poly = " ".join(pts)
    color = "#22c55e" if vals[-1] >= initial_eq else "#ef4444"
    return (
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:160px;background:#0b1220;border-radius:10px">'
        f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{poly}"/>'
        f'<text x="20" y="22" fill="#94a3b8" font-size="11">Min: ${mn:.2f} | Max: ${mx:.2f} | Actual: ${vals[-1]:.2f}</text>'
        f'</svg>'
    )


def _mode_badge(mode: str) -> str:
    m = str(mode).upper()
    if m == "LIVE":
        return '<span class="badge live">LIVE · Dinero Real</span>'
    return '<span class="badge paper">PAPER · Ficticio</span>'


def _safe_load_json(path: str) -> dict[str, Any]:
    try:
        p = Path(path)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _build_dynamic_docs_card(active_id: str, active_meta: dict[str, Any], st: dict[str, Any], brain: dict[str, Any]) -> str:
    """Genera la Ficha Técnica Dinámica leyendo parámetros y métricas reales desde registry/state/artifacts."""
    eq = float(st.get("equity_usd", active_meta.get("initial_equity_usd", 100.0)) or 100.0)
    init_eq = float(active_meta.get("initial_equity_usd", 100.0) or 100.0)
    n_pos = len(st.get("open_positions") or [])
    ts_utc = html.escape(str(st.get("ts_utc", "N/A")))

    exp_ret = "N/D"
    exp_dd = "N/D"
    exp_extra = "N/D"
    concept = ""
    logic = ""
    params = ""
    coins_line = ""

    wl_coins = [str(x.get("coin", "")) for x in (st.get("watchlist") or []) if isinstance(x, dict) and x.get("coin")]
    open_coins = [str(c) for c in (st.get("open_positions") or [])]
    dyn_coins = list(dict.fromkeys(open_coins + wl_coins))

    if active_id == "core_rl":
        mr = _safe_load_json("artifacts/s01_meta_router_comparison.json").get("B_SOFT_PROB_2MOD") or {}
        if mr:
            exp_ret = f"+{mr.get('cagr_pct', 0):.2f}%/año ({mr.get('total_return_pct', 0):+.2f}% OOS 2024–2026)"
            exp_dd = f"{mr.get('max_dd_pct', 0):.2f}%"
            exp_extra = f"Sharpe {mr.get('sharpe', 0):.3f} · Calmar {mr.get('calmar', 0):.3f}"
        pb = float(brain.get("p_bull", 0.0)) * 100.0
        pbe = float(brain.get("p_bear", 0.0)) * 100.0
        coins_line = "Fijas (3): BTC, ETH, SOL — perpetuos en Hyperliquid."
        concept = "Estrategia principal multi-régimen sobre BTC, ETH y SOL. Mezcla suavemente el especialista alcista (RL) y el bajista estructural según la probabilidad causal del mercado."
        logic = "B_SOFT_PROB_2MOD sin RANGE: w = P(BULL)·QR-SAC_v3 + P(BEAR)·BEAR_Estructural. Escudos: FnG ≤ 15 apaga shorts, anti-squeeze por funding z-score, radar de noticias Gemini 2-tier."
        params = f"Régimen vivo: {html.escape(str(brain.get('regime_label', 'WAIT')))} (Bull {pb:.1f}% / Bear {pbe:.1f}%) · Seeds: {brain.get('n_seeds', 5)} · LightGBM: {brain.get('lgbm_priors_active', True)} · SL catástrofe 20% / TP 80% (Swing)"
    elif active_id == "meme_blowoff":
        s02 = _safe_load_json("artifacts/s02_t24h_filters_and_sizing.json")
        res = next((r for r in (s02.get("sizing_best_filter") or []) if r.get("name") == "F3_RED_DAY1_ONLY_5pct"), {})
        if res:
            exp_ret = f"+{res.get('cagr_pct', 0):.2f}%/año (515 lanzamientos Binance 2023–2026)"
            exp_dd = f"{res.get('max_dd_pct', 0):.2f}%"
            exp_extra = f"WR {res.get('wr_pct', 0):.1f}% · PF {res.get('pf', 0):.2f} · Calmar {res.get('calmar', 0):.2f}"
        n_known = int(st.get("known_symbols_count", 0) or 0)
        n_pend = len(st.get("pending_watch") or {})
        coins_line = (
            f"Binance USDT (data-api.binance.vision, {n_known} pares vigilados). "
            f"En ventana 24h: {n_pend} | Abiertas/cola ({len(dyn_coins)}): {', '.join(dyn_coins[:15]) or 'esperando próximo lanzamiento nuevo'}"
        )
        concept = "Arbitraje estadístico de lanzamientos Día-0 en Binance: 99.6% de las monedas caen bajo su precio inicial en 58d, pero solo se shortean las que confirman presión vendedora cerrando en rojo el Día 1."
        logic = "F3_RED_DAY1_ONLY: detecta nuevos pares USDT vía data-api.binance.vision -> espera 24h desde primera vela 1h (P0) -> si close_24h < P0 abre SHORT Isolated 1x. Descarta monedas verdes en Día 1."
        params = f"Máx 10 slots · 5%/trade (mín $5.00) · SL 35% · TP 50% · Max hold 30d · FUNDING_BLEED -8% (drag conservador 8h) · Evaluados: {len(st.get('evaluated_symbols') or {})}"
    elif active_id == "market_neutral_ls":
        s03 = _safe_load_json("artifacts/s03_s04_backtest_30d.json")
        res = next((r for r in (s03.get("results") or []) if r.get("strategy") == "S03_MARKET_NEUTRAL"), {})
        if res:
            exp_ret = f"{res.get('return_30d_pct', 0):+.2f}% (30d 1h)"
            exp_dd = f"{res.get('max_dd_pct', 0):.2f}%"
            exp_extra = f"WR {res.get('win_rate_pct', 0):.1f}% · PF {res.get('profit_factor', 0):.2f}"
        coins_line = f"Top 16 altcoins más líquidas de Hyperliquid (excl. BTC/ETH/SOL). En ranking/abiertas ahora ({len(dyn_coins)}): {', '.join(dyn_coins[:16]) or 'esperando escaneo'}"
        concept = "Estrategia Long/Short Dollar-Neutral (beta ≈ 0) en laboratorio: apuesta al diferencial entre las altcoins más fuertes y las más débiles sin depender de BTC."
        logic = "Ranking por momentum ajustado a volatilidad: (ret_24h + 0.5·ret_72h) / rvol_72h. Rebalanceo cada 24h: Long Top-2 / Short Bottom-2."
        params = f"4 patas (2L + 2S) · Nocional ~14% c/u (mín $11) · SL 8% · TP 25% · Max hold 72h · Ranking actual: {len(wl_coins)} pares"
    elif active_id == "funding_extreme":
        s04 = _safe_load_json("artifacts/s04_focused_ablation.json")
        res = next((r for r in (s04.get("results") or []) if r.get("name") == "2_2SLOTS_+DYNSIZE"), {})
        if res:
            exp_ret = f"+{res.get('ret_30d_pct', 0):.2f}% (30d 1h, ventana volátil)"
            exp_dd = f"{res.get('max_dd_pct', 0):.2f}%"
            exp_extra = f"WR {res.get('wr_pct', 0):.1f}% · PF {res.get('pf', 0):.2f} · {res.get('trades', 0)} trades"
        coins_line = f"Todos los ~235 perpetuos líquidos de Hyperliquid (Vol ≥ $3M, OI ≥ $1M). Abiertas/anomalías ahora ({len(dyn_coins)}): {', '.join(dyn_coins[:15]) or 'sin anomalías >=45%/año'}"
        concept = "Estrategia contrarian + carry puro (reglas homogéneas sin IA): cobra funding extremo y aprovecha cierres forzosos cuando el apalancamiento se satura."
        logic = "Escanea ~235 perps (Vol ≥ $3M, OI ≥ $1M). Entra LONG si funding ≤ -45%/año o SHORT si ≥ +45%/año. Cierra si |funding| < 10%/año, SL, TP o 36h."
        params = f"2 slots · DYN_SIZE: 18% × clamp(|ann|/80, 0.75, 1.35) (mín $10.80) · SL 6% · TP 12% · Max hold 36h · Anomalías activas: {len(wl_coins)}"

    return (
        f'<div class="card" style="margin-top:14px">'
        f'<div class="lbl" style="margin-bottom:8px">Ficha Técnica Dinámica — {html.escape(active_meta["name"])} ({html.escape(active_id)})</div>'
        f'<table>'
        f'<tr><th style="width:210px">Modo / Capital / Posiciones</th><td>{_mode_badge(active_meta.get("mode", "PAPER"))} · Base ${init_eq:.2f} · Actual <b>${eq:.2f}</b> · Abiertas: {n_pos} · Última sync: {ts_utc}</td></tr>'
        f'<tr><th>Monedas en las que opera</th><td>{html.escape(coins_line)}</td></tr>'
        f'<tr><th>Rentabilidad esperada (ref.)</th><td><b>{html.escape(exp_ret)}</b> · MaxDD ref.: {html.escape(exp_dd)} · {html.escape(exp_extra)}</td></tr>'
        f'<tr><th>Concepto y objetivo</th><td>{html.escape(concept)}</td></tr>'
        f'<tr><th>Lógica interna</th><td>{html.escape(logic)}</td></tr>'
        f'<tr><th>Parámetros activos en vivo</th><td>{html.escape(params)}</td></tr>'
        f'</table>'
        f'</div>'
    )


def render_html(
    payload: dict[str, Any],
    strategies: list[dict[str, Any]] | None = None,
    active_strategy_id: str = "core_rl",
    summaries: dict[str, dict[str, Any]] | None = None,
) -> str:
    st = payload.get("state") or {}
    strat_list = strategies or load_strategies_registry()
    active_meta = next((s for s in strat_list if s["id"] == active_strategy_id), strat_list[0])
    initial_eq = float(active_meta.get("initial_equity_usd", 50.0))

    eq = float(st.get("equity_usd", initial_eq))
    pnl_pct = ((eq / max(initial_eq, 1e-6)) - 1.0) * 100.0
    peak = float(st.get("peak_equity_usd", max(eq, initial_eq)))
    dd_pct = ((peak - eq) / max(peak, 1e-6)) * 100.0
    trades_closed = int(st.get("total_trades_closed", len(payload.get("closed_trades", []))))
    open_pos = st.get("open_positions_detail") or {}
    pending_orders = st.get("pending_limit_orders") or {}
    brain = st.get("brain_meta") or {}
    news = st.get("recent_news") or []
    snap = st.get("l2_snapshot") or {}
    whales = st.get("hl_whales_btc_eth_sol") or {}
    watchlist = st.get("watchlist") or []
    signals_log = st.get("signals_log") or []
    chart = _svg_equity_chart(payload.get("history", []), initial_eq=initial_eq)

    # Sidebar de estrategias
    sidebar_items = []
    for s in strat_list:
        sid = s["id"]
        sm = (summaries or {}).get(sid, {})
        s_eq = float(sm.get("equity_usd", s.get("initial_equity_usd", 50.0)))
        s_init = float(s.get("initial_equity_usd", 50.0))
        s_pnl = ((s_eq / max(s_init, 1e-6)) - 1.0) * 100.0
        s_pos = int(sm.get("open_positions_count", 0))
        active_cls = "strat-item active" if sid == active_meta["id"] else "strat-item"
        sidebar_items.append(
            f'<a href="/?strategy={html.escape(sid)}" class="{active_cls}">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;gap:6px">'
            f'<b>{html.escape(s["name"])}</b>{_mode_badge(s.get("mode", "PAPER"))}</div>'
            f'<div style="font-size:12px;color:#94a3b8;margin-top:6px">'
            f'Eq: <b>${s_eq:.2f}</b> (<span style="color:{"#22c55e" if s_pnl>=0 else "#ef4444"}">{s_pnl:+.2f}%</span>) · Pos: {s_pos}</div>'
            f'</a>'
        )
    sidebar_html = "".join(sidebar_items)

    pos_rows = "".join(
        f"<tr><td><b>{html.escape(c)}</b></td><td>{html.escape(str(d.get('direction')))}</td>"
        f"<td>${d.get('entry_price', 0):.4f}</td><td>${d.get('notional_usd', 0):.2f}</td>"
        f"<td>${d.get('stop_loss_price', 0):.4f}</td><td>${d.get('take_profit_price', 0):.4f}</td>"
        f"<td style='color:{'#22c55e' if d.get('unrealized_pnl_usd', 0) >= 0 else '#ef4444'}'>${d.get('unrealized_pnl_usd', 0):+.4f}</td></tr>"
        for c, d in open_pos.items()
    ) or "<tr><td colspan='7' style='color:#64748b'>Sin posiciones abiertas actualmente (100% USDC)</td></tr>"

    closed_rows = "".join(
        f"<tr><td>{html.escape(str(t.get('symbol', '')))}</td>"
        f"<td>{html.escape(str(t.get('reason', '')))}</td>"
        f"<td style='color:{'#22c55e' if t.get('net_pnl_usd', 0) >= 0 else '#ef4444'}'>${t.get('net_pnl_usd', 0):+.4f}</td></tr>"
        for t in payload.get("closed_trades", [])[:15]
    ) or "<tr><td colspan='3' style='color:#64748b'>Aún no hay trades cerrados</td></tr>"

    if active_meta["id"] == "meme_blowoff":
        extra_card = (
            f'<div class="card"><div class="lbl">Escáner Alt/Meme</div>'
            f'<div class="val" style="font-size:15px">Candidatos: {len(watchlist)} | Pendientes: {len(pending_orders)}</div>'
            f'<div style="color:#94a3b8;font-size:11px;margin-top:4px">Breakout Inicial + Short Agotamiento 15m</div></div>'
        )
        wl_rows = "".join(
            f"<tr><td><b>{html.escape(str(w.get('coin')))}</b></td>"
            f"<td style='color:{'#22c55e' if w.get('ret_24h_pct', 0)>=0 else '#ef4444'}'>{w.get('ret_24h_pct', 0):+.2f}%</td>"
            f"<td>${w.get('day_vlm_m', 0):.1f}M</td><td>${w.get('oi_m', 0):.1f}M</td>"
            f"<td>{w.get('funding_ann_pct', 0):+.1f}%</td></tr>"
            for w in watchlist[:10]
        ) or "<tr><td colspan='5' style='color:#64748b'>Esperando primer escaneo de 235 perps</td></tr>"
        sig_rows = "".join(
            f"<tr><td><b>{html.escape(str(s.get('coin')))}</b></td>"
            f"<td>{html.escape(str(s.get('phase')))}</td>"
            f"<td>{s.get('ret_48h_low', 0):+.1f}%</td>"
            f"<td>{s.get('ret_6h_high', 0):+.1f}%</td>"
            f"<td>{html.escape(str(s.get('reason', ''))[:80])}</td></tr>"
            for s in signals_log[:10]
        ) or "<tr><td colspan='5' style='color:#64748b'>Sin señales evaluadas aún</td></tr>"
        right_top = f'<div class="card"><div class="lbl" style="margin-bottom:8px">Top Volátiles Hyperliquid (Alt/Meme)</div><table><tr><th>Par</th><th>24h</th><th>Vol</th><th>OI</th><th>Fund/a</th></tr>{wl_rows}</table></div>'
        left_bottom = f'<div class="card"><div class="lbl" style="margin-bottom:8px">Evaluación Patrones 15m (Breakout / Blow-Off)</div><table><tr><th>Par</th><th>Fase</th><th>vs Min48h</th><th>vs Max6h</th><th>Detalle</th></tr>{sig_rows}</table></div>'
    elif active_meta["id"] == "market_neutral_ls":
        extra_card = (
            f'<div class="card"><div class="lbl">Exposición Market-Neutral</div>'
            f'<div class="val" style="font-size:15px">Pares rankeados: {len(watchlist)}</div>'
            f'<div style="color:#94a3b8;font-size:11px;margin-top:4px">Long Top-2 / Short Bottom-2 · Rebalance 24h</div></div>'
        )
        wl_rows = "".join(
            f"<tr><td><b>{html.escape(str(w.get('coin')))}</b></td>"
            f"<td><b>{w.get('score', 0):+.2f}</b></td>"
            f"<td style='color:{'#22c55e' if w.get('ret_24h_pct', 0)>=0 else '#ef4444'}'>{w.get('ret_24h_pct', 0):+.2f}%</td>"
            f"<td>{w.get('ret_72h_pct', 0):+.2f}%</td>"
            f"<td>${w.get('day_vlm_m', 0):.1f}M</td></tr>"
            for w in watchlist[:10]
        ) or "<tr><td colspan='5' style='color:#64748b'>Esperando ranking 1h Hyperliquid</td></tr>"
        right_top = f'<div class="card"><div class="lbl" style="margin-bottom:8px">Ranking Momentum Risk-Adjusted</div><table><tr><th>Par</th><th>Score</th><th>24h</th><th>72h</th><th>Vol</th></tr>{wl_rows}</table></div>'
        left_bottom = '<div class="card"><div class="lbl" style="margin-bottom:8px">Regla de Riesgo S03</div><div style="font-size:13px;color:#94a3b8">Beta ~ 0 respecto a BTC: $14 Long en las 2 altcoins más fuertes + $14 Short en las 2 más débiles. SL protector 8% por pata.</div></div>'
    elif active_meta["id"] == "funding_extreme":
        extra_card = (
            f'<div class="card"><div class="lbl">Anomalías Detectadas</div>'
            f'<div class="val" style="font-size:15px">|Fund/año| >= 45%: {len(watchlist)}</div>'
            f'<div style="color:#94a3b8;font-size:11px;margin-top:4px">SL 6% · TP 12% · Cierra si |Fund| &lt; 10%</div></div>'
        )
        wl_rows = "".join(
            f"<tr><td><b>{html.escape(str(w.get('coin')))}</b></td>"
            f"<td>{html.escape(str(w.get('signal', '')))}</td>"
            f"<td style='color:{'#22c55e' if w.get('ann_funding_pct', 0)<0 else '#f59e0b'}'><b>{w.get('ann_funding_pct', 0):+.1f}%</b></td>"
            f"<td>{w.get('basis_bps', 0):+.1f} bps</td>"
            f"<td>${w.get('day_vlm_m', 0):.1f}M</td></tr>"
            for w in watchlist[:10]
        ) or "<tr><td colspan='5' style='color:#64748b'>Sin anomalías &gt;=45%/año en este ciclo</td></tr>"
        right_top = f'<div class="card"><div class="lbl" style="margin-bottom:8px">Radar Funding / Basis Extremo</div><table><tr><th>Par</th><th>Señal</th><th>Fund/año</th><th>Basis</th><th>Vol</th></tr>{wl_rows}</table></div>'
        left_bottom = '<div class="card"><div class="lbl" style="margin-bottom:8px">Regla de Riesgo S04</div><div style="font-size:13px;color:#94a3b8">Opera solo cuando el funding anualizado supera ±45% con liquidez verificada (Vol >= $3M, OI >= $1M) para cobrar tasa y capturar squeezes.</div></div>'
    else:
        extra_card = (
            f'<div class="card"><div class="lbl">Gemini Free Tier</div><div class="val" style="font-size:17px">N1: {st.get("gemini_screener_calls", 0)}/120 | N2: {st.get("gemini_escalator_calls", 0)}/15</div></div>'
            f'<div class="card"><div class="lbl">Orquestador S01 ({html.escape(str(brain.get("regime_label", "WAIT")))})</div><div class="val" style="font-size:13.5px">{html.escape(str(brain.get("shielded_weights", "N/A")))}<br/><span style="color:#94a3b8;font-size:11px">Bull {float(brain.get("p_bull",0))*100:.0f}% · Bear {float(brain.get("p_bear",0))*100:.0f}% | FnG={brain.get("fng_value", 50)}</span></div></div>'
        )
        mkt_rows = "".join(
            f"<tr><td><b>{html.escape(c)}</b></td><td>${d.get('mid', 0):,.2f}</td>"
            f"<td>{d.get('obi', 0):+.3f}</td><td>{d.get('funding_1h', 0)*100:+.4f}%</td>"
            f"<td>{whales.get(c, 0):+.2f}</td></tr>"
            for c, d in snap.items()
        ) or "<tr><td colspan='5' style='color:#64748b'>Esperando snapshot Hyperliquid</td></tr>"
        news_rows = "".join(
            f"<tr><td>{html.escape(str(n.get('model', '')))}</td>"
            f"<td><b>{n.get('severity', 0)}/10</b></td>"
            f"<td>{html.escape(str(n.get('regime', '')))}</td>"
            f"<td>{html.escape(str(n.get('title', '')))}</td></tr>"
            for n in news[:10]
        ) or "<tr><td colspan='4' style='color:#64748b'>Sin eventos de noticias evaluados todavía</td></tr>"
        right_top = f'<div class="card"><div class="lbl" style="margin-bottom:8px">Hyperliquid L2 + Ballenas</div><table><tr><th>Par</th><th>Mid</th><th>OBI L2</th><th>Fund 1h</th><th>Whales</th></tr>{mkt_rows}</table></div>'
        left_bottom = f'<div class="card"><div class="lbl" style="margin-bottom:8px">Radar Emocional Gemini (51+ Fuentes + Polymarket)</div><table><tr><th>Modelo</th><th>Sev</th><th>Régimen</th><th>Titular</th></tr>{news_rows}</table></div>'

    return f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8"/>
  <meta http-equiv="refresh" content="30"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>THERMOS — Multi-Estrategia</title>
  <style>
    *{{box-sizing:border-box}}
    body{{font-family:system-ui,-apple-system,sans-serif;background:#060b16;color:#e2e8f0;margin:0}}
    .layout{{display:flex;min-height:100vh}}
    .sidebar{{width:290px;background:#0b1220;border-right:1px solid #1e293b;padding:18px;flex-shrink:0}}
    .brand{{font-size:18px;font-weight:800;letter-spacing:.5px;margin-bottom:4px}}
    .brand-sub{{font-size:12px;color:#64748b;margin-bottom:16px}}
    .strat-item{{display:block;text-decoration:none;color:inherit;background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:11px;margin-bottom:10px}}
    .strat-item.active{{border-color:#38bdf8;background:#111c33}}
    .badge{{font-size:10px;padding:2px 7px;border-radius:999px;font-weight:700;white-space:nowrap}}
    .badge.paper{{background:#1e3a8a;color:#93c5fd}}
    .badge.live{{background:#14532d;color:#86efac}}
    .main{{flex:1;padding:20px;max-width:1180px}}
    .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin-bottom:16px}}
    .card{{background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:14px}}
    .lbl{{font-size:11px;color:#94a3b8;text-transform:uppercase;letter-spacing:.4px}}
    .val{{font-size:22px;font-weight:700;margin-top:4px}}
    table{{width:100%;border-collapse:collapse;font-size:12.5px}}
    th,td{{text-align:left;padding:7px;border-bottom:1px solid #1e293b}}
    th{{color:#94a3b8;font-weight:600}}
    h1{{margin:0;font-size:21px;display:flex;align-items:center;gap:10px;flex-wrap:wrap}}
    .sub{{color:#94a3b8;font-size:12.5px;margin:6px 0 16px}}
    .two{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
    @media(max-width:900px){{.layout{{flex-direction:column}}.sidebar{{width:100%;border-right:0;border-bottom:1px solid #1e293b}}.two{{grid-template-columns:1fr}}}}
  </style>
</head>
<body>
<div class="layout">
  <aside class="sidebar">
    <div class="brand">THERMOS</div>
    <div class="brand-sub">Selector de Estrategias (24/7)</div>
    {sidebar_html}
  </aside>
  <main class="main">
    <h1>{html.escape(active_meta['name'])} {_mode_badge(active_meta.get('mode', 'PAPER'))}</h1>
    <div class="sub">{html.escape(active_meta.get('description', ''))} | Última UTC: {html.escape(str(st.get('ts_utc', 'N/A')))} | Ciclos: {payload.get('total_cycles', 0)}</div>

    <div class="grid">
      <div class="card"><div class="lbl">Equity Actual</div><div class="val">${eq:.2f} <span style="font-size:14px;color:{'#22c55e' if pnl_pct>=0 else '#ef4444'}">({pnl_pct:+.2f}%)</span></div></div>
      <div class="card"><div class="lbl">Drawdown Actual</div><div class="val">{dd_pct:.2f}%</div></div>
      <div class="card"><div class="lbl">Trades Cerrados</div><div class="val">{trades_closed}</div></div>
      {extra_card}
    </div>

    <div class="card" style="margin-bottom:14px"><div class="lbl" style="margin-bottom:8px">Curva de Equity</div>{chart}</div>

    <div class="two">
      <div class="card"><div class="lbl" style="margin-bottom:8px">Posiciones Abiertas</div><table><tr><th>Par</th><th>Dir</th><th>Entrada</th><th>Nocional</th><th>SL</th><th>TP</th><th>uPnL</th></tr>{pos_rows}</table></div>
      {right_top}
    </div>

    <div class="two" style="margin-top:14px">
      {left_bottom}
      <div class="card"><div class="lbl" style="margin-bottom:8px">Últimos Trades Cerrados</div><table><tr><th>Par</th><th>Motivo</th><th>PnL Neto</th></tr>{closed_rows}</table></div>
    </div>

    {_build_dynamic_docs_card(active_strategy_id, active_meta, st, brain)}
  </main>
</div>
</body>
</html>"""


def make_handler(registry_path: Path = DEFAULT_REGISTRY_PATH):
    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            strategies = load_strategies_registry(registry_path)
            strat_map = {s["id"]: s for s in strategies}
            active_id = qs.get("strategy", [strategies[0]["id"]])[0]
            if active_id not in strat_map:
                active_id = strategies[0]["id"]

            if parsed.path.startswith("/api/strategies"):
                body = json.dumps(strategies, indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
            elif parsed.path.startswith("/api/status"):
                payload = load_dashboard_payload(Path(strat_map[active_id]["data_dir"]))
                body = json.dumps({"strategy": strat_map[active_id], **payload}, indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
            else:
                summaries: dict[str, dict[str, Any]] = {}
                active_payload: dict[str, Any] = {}
                for s in strategies:
                    p = load_dashboard_payload(Path(s["data_dir"]))
                    st = p.get("state") or {}
                    summaries[s["id"]] = {
                        "equity_usd": st.get("equity_usd", s.get("initial_equity_usd", 50.0)),
                        "open_positions_count": len(st.get("open_positions") or []),
                    }
                    if s["id"] == active_id:
                        active_payload = p
                body = render_html(
                    active_payload,
                    strategies=strategies,
                    active_strategy_id=active_id,
                    summaries=summaries,
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return DashboardHandler


def main() -> None:
    p = argparse.ArgumentParser(description="THERMOS Multi-Strategy Web Dashboard")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH))
    args = p.parse_args()

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(Path(args.registry)))
    print(f"THERMOS Multi-Strategy Dashboard escuchando en http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
