"""Dashboard web ligero (solo lectura, cero dependencias extra) para monitorear THERMOS Fase 2."""

from __future__ import annotations

import argparse
import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

DEFAULT_DATA_DIR = Path("artifacts/phase2_shadow")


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


def _svg_equity_chart(history: list[dict[str, Any]]) -> str:
    if len(history) < 2:
        eq = history[0]["eq"] if history else 50.0
        return (
            f'<svg viewBox="0 0 640 160" class="w-full h-40">'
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
    color = "#22c55e" if vals[-1] >= 50.0 else "#ef4444"
    return (
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:160px;background:#0b1220;border-radius:10px">'
        f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{poly}"/>'
        f'<text x="20" y="22" fill="#94a3b8" font-size="11">Min: ${mn:.2f} | Max: ${mx:.2f} | Actual: ${vals[-1]:.2f}</text>'
        f'</svg>'
    )


def render_html(payload: dict[str, Any]) -> str:
    st = payload.get("state") or {}
    eq = float(st.get("equity_usd", 50.0))
    pnl_pct = ((eq / 50.0) - 1.0) * 100.0
    peak = float(st.get("peak_equity_usd", max(eq, 50.0)))
    dd_pct = ((peak - eq) / max(peak, 1e-6)) * 100.0
    trades_closed = int(st.get("total_trades_closed", len(payload.get("closed_trades", []))))
    open_pos = st.get("open_positions_detail") or {}
    brain = st.get("brain_meta") or {}
    news = st.get("recent_news") or []
    snap = st.get("l2_snapshot") or {}
    whales = st.get("hl_whales_btc_eth_sol") or {}
    chart = _svg_equity_chart(payload.get("history", []))

    pos_rows = "".join(
        f"<tr><td><b>{html.escape(c)}</b></td><td>{html.escape(str(d.get('direction')))}</td>"
        f"<td>${d.get('entry_price', 0):.4f}</td><td>${d.get('notional_usd', 0):.2f}</td>"
        f"<td>${d.get('stop_loss_price', 0):.4f}</td><td>${d.get('take_profit_price', 0):.4f}</td>"
        f"<td style='color:{'#22c55e' if d.get('unrealized_pnl_usd', 0) >= 0 else '#ef4444'}'>${d.get('unrealized_pnl_usd', 0):+.4f}</td></tr>"
        for c, d in open_pos.items()
    ) or "<tr><td colspan='7' style='color:#64748b'>Sin posiciones abiertas actualmente (100% USDC)</td></tr>"

    news_rows = "".join(
        f"<tr><td>{html.escape(str(n.get('model', '')))}</td>"
        f"<td><b>{n.get('severity', 0)}/10</b></td>"
        f"<td>{html.escape(str(n.get('regime', '')))}</td>"
        f"<td>{html.escape(str(n.get('title', '')))}</td></tr>"
        for n in news[:10]
    ) or "<tr><td colspan='4' style='color:#64748b'>Sin eventos de noticias evaluados todavía</td></tr>"

    mkt_rows = "".join(
        f"<tr><td><b>{html.escape(c)}</b></td><td>${d.get('mid', 0):,.2f}</td>"
        f"<td>{d.get('obi', 0):+.3f}</td><td>{d.get('funding_1h', 0)*100:+.4f}%</td>"
        f"<td>{whales.get(c, 0):+.2f}</td></tr>"
        for c, d in snap.items()
    ) or "<tr><td colspan='5' style='color:#64748b'>Esperando snapshot Hyperliquid</td></tr>"

    closed_rows = "".join(
        f"<tr><td>{html.escape(str(t.get('symbol', '')))}</td>"
        f"<td>{html.escape(str(t.get('reason', '')))}</td>"
        f"<td style='color:{'#22c55e' if t.get('net_pnl_usd', 0) >= 0 else '#ef4444'}'>${t.get('net_pnl_usd', 0):+.4f}</td></tr>"
        for t in payload.get("closed_trades", [])[:15]
    ) or "<tr><td colspan='3' style='color:#64748b'>Aún no hay trades cerrados</td></tr>"

    return f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8"/>
  <meta http-equiv="refresh" content="30"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>THERMOS — Fase 2 Paper Trading</title>
  <style>
    body{{font-family:system-ui,-apple-system,sans-serif;background:#060b16;color:#e2e8f0;margin:0;padding:20px}}
    .wrap{{max-width:1160px;margin:0 auto}}
    .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-bottom:18px}}
    .card{{background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:14px}}
    .lbl{{font-size:12px;color:#94a3b8;text-transform:uppercase}}
    .val{{font-size:24px;font-weight:700;margin-top:4px}}
    table{{width:100%;border-collapse:collapse;font-size:13px}}
    th,td{{text-align:left;padding:8px;border-bottom:1px solid #1e293b}}
    th{{color:#94a3b8;font-weight:600}}
    h1{{margin:0 0 6px;font-size:22px}}
    .sub{{color:#94a3b8;font-size:13px;margin-bottom:18px}}
    .two{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
    @media(max-width:850px){{.two{{grid-template-columns:1fr}}}}
  </style>
</head>
<body>
<div class="wrap">
  <h1>THERMOS — Fase 2 Paper Trading ($50 USDC Virtuales)</h1>
  <div class="sub">Última actualización UTC: {html.escape(str(st.get('ts_utc', 'N/A')))} | Ciclos: {payload.get('total_cycles', 0)} | Auto-refresh 30s</div>

  <div class="grid">
    <div class="card"><div class="lbl">Equity Actual</div><div class="val">${eq:.2f} <span style="font-size:14px;color:{'#22c55e' if pnl_pct>=0 else '#ef4444'}">({pnl_pct:+.2f}%)</span></div></div>
    <div class="card"><div class="lbl">Drawdown Actual</div><div class="val">{dd_pct:.2f}%</div></div>
    <div class="card"><div class="lbl">Progreso Fase 2</div><div class="val">{trades_closed} / 15-20 trades</div></div>
    <div class="card"><div class="lbl">Gemini Free Tier</div><div class="val" style="font-size:18px">N1: {st.get('gemini_screener_calls', 0)}/120 | N2: {st.get('gemini_escalator_calls', 0)}/15</div></div>
    <div class="card"><div class="lbl">Cerebro RL + Bloque 2</div><div class="val" style="font-size:14px">{html.escape(str(brain.get('shielded_weights', 'N/A')))}<br/><span style="color:#94a3b8;font-size:11px">LGBM={brain.get('lgbm_priors_active', False)} | BearShield={brain.get('bear_regime_shield', False)} | FnG={brain.get('fng_value', 50)} | Macro={brain.get('macro_risk_on_score', 0):+.3f}</span></div></div>
  </div>

  <div class="card" style="margin-bottom:16px"><div class="lbl" style="margin-bottom:8px">Curva de Equity</div>{chart}</div>

  <div class="two">
    <div class="card"><div class="lbl" style="margin-bottom:8px">Posiciones Abiertas</div><table><tr><th>Par</th><th>Dir</th><th>Entrada</th><th>Nocional</th><th>SL</th><th>TP</th><th>uPnL</th></tr>{pos_rows}</table></div>
    <div class="card"><div class="lbl" style="margin-bottom:8px">Hyperliquid L2 + Ballenas</div><table><tr><th>Par</th><th>Mid</th><th>OBI L2</th><th>Fund 1h</th><th>Whales</th></tr>{mkt_rows}</table></div>
  </div>

  <div class="two" style="margin-top:14px">
    <div class="card"><div class="lbl" style="margin-bottom:8px">Radar Emocional Gemini (51+ Fuentes + Polymarket)</div><table><tr><th>Modelo</th><th>Sev</th><th>Régimen</th><th>Titular</th></tr>{news_rows}</table></div>
    <div class="card"><div class="lbl" style="margin-bottom:8px">Últimos Trades Cerrados</div><table><tr><th>Par</th><th>Motivo</th><th>PnL Neto</th></tr>{closed_rows}</table></div>
  </div>
</div>
</body>
</html>"""


def make_handler(data_dir: Path):
    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            payload = load_dashboard_payload(data_dir=data_dir)
            if self.path.startswith("/api/status"):
                body = json.dumps(payload, indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
            else:
                body = render_html(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return DashboardHandler


def main() -> None:
    p = argparse.ArgumentParser(description="THERMOS Phase 2 Web Dashboard")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--data-dir", default="artifacts/phase2_shadow")
    args = p.parse_args()

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(Path(args.data_dir)))
    print(f"THERMOS Dashboard escuchando en http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
