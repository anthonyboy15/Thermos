"""Entrenamiento GPU (Google Colab L4/A100) de TrajectoryGRU sobre lanzamientos 2023-2025 + Auditoría OOS 2026."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from thermos.execution.shadow_paper import ShadowPaperEngine
from thermos.strategies.trajectory_gru import (
    TRAJ_FEATURE_COLS,
    TrajectoryGRU,
    build_trajectory_features_1h,
)


def label_atr_triple_barrier_3class(df: pl.DataFrame, horizon_h: int = 36) -> np.ndarray:
    """Etiqueta 3 clases [0=CASH, 1=LONG, 2=SHORT] usando barreras dinámicas por ATR_1h (SL-first)."""
    n = len(df)
    y = np.zeros(n, dtype=np.int64)
    syms = df["symbol"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    atrs = df["atr_1h_norm"].to_numpy()
    hours = df["hours_since_listing"].to_numpy()

    _, start_idx, counts = np.unique(syms, return_index=True, return_counts=True)
    for s_i, cnt in tqdm(zip(start_idx, counts), total=len(start_idx), desc="ATR Triple Barrier", unit="coin"):
        e_i = s_i + cnt
        for i in range(s_i, e_i - 2):
            c0 = closes[i]
            if c0 <= 0 or hours[i] < 6.0:
                continue
            atr_pct = max(float(atrs[i]), 0.015)
            tp_d = min(max(4.0 * atr_pct, 0.10), 0.25)
            sl_d = min(max(2.0 * atr_pct, 0.05), 0.12)

            hi_w = highs[i + 1 : min(i + 1 + horizon_h, e_i)]
            lo_w = lows[i + 1 : min(i + 1 + horizon_h, e_i)]

            long_hit = False
            if hours[i] <= 24.0 * 16.0:
                for h, l in zip(hi_w, lo_w):
                    if l <= c0 * (1.0 - sl_d):
                        break
                    if h >= c0 * (1.0 + tp_d):
                        long_hit = True
                        break

            short_hit = False
            if not long_hit:
                for h, l in zip(hi_w, lo_w):
                    if h >= c0 * (1.0 + sl_d):
                        break
                    if l <= c0 * (1.0 - tp_d):
                        short_hit = True
                        break

            if long_hit:
                y[i] = 1
            elif short_hit:
                y[i] = 2
    return y


def build_sequence_windows(
    df: pl.DataFrame,
    y: np.ndarray,
    seq_len: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construye ventanas [M, L, 18] sin cruzar fronteras de símbolos."""
    syms = df["symbol"].to_numpy()
    onboard = df["onboard_ms"].to_numpy()
    feats = df.select(TRAJ_FEATURE_COLS).to_numpy().astype(np.float32)

    x_list, y_list, ob_list, row_idx_list = [], [], [], []
    _, start_idx, counts = np.unique(syms, return_index=True, return_counts=True)
    for s_i, cnt in zip(start_idx, counts):
        e_i = s_i + cnt
        for i in range(s_i + seq_len - 1, e_i - 2):
            x_list.append(feats[i - seq_len + 1 : i + 1])
            y_list.append(y[i])
            ob_list.append(onboard[i])
            row_idx_list.append(i)

    return (
        np.asarray(x_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.int64),
        np.asarray(ob_list, dtype=np.int64),
        np.asarray(row_idx_list, dtype=np.int64),
    )


def simulate_50usd_gru_oos(
    oos_df: pl.DataFrame,
    probs_by_row: dict[int, tuple[float, float, float]],
    df_15m: pl.DataFrame | None,
    conf_thr: float,
) -> dict[str, Any]:
    engine = ShadowPaperEngine(equity_usd=50.0, taker_fee_bps=4.5, maker_fee_bps=1.5)
    df = oos_df.with_row_index("_orig_idx")
    p_l = np.array([probs_by_row.get(int(i), (1.0, 0.0, 0.0))[1] for i in df["_orig_idx"].to_list()], dtype=np.float32)
    p_s = np.array([probs_by_row.get(int(i), (1.0, 0.0, 0.0))[2] for i in df["_orig_idx"].to_list()], dtype=np.float32)
    df = df.with_columns([pl.Series("p_long", p_l), pl.Series("p_short", p_s)]).sort(["open_ts_ms", "symbol"])

    sub_15m: dict[tuple[str, int], list[tuple[float, float, float, float]]] = {}
    if df_15m is not None:
        oos_syms = list(df["symbol"].unique().to_list())
        sub = df_15m.filter(pl.col("symbol").is_in(oos_syms)).with_columns(
            ((pl.col("open_ts_ms") // 3_600_000) * 3_600_000).alias("hour_ms")
        )
        for row in sub.select(["symbol", "hour_ms", "open", "high", "low", "close"]).iter_rows():
            sub_15m.setdefault((row[0], row[1]), []).append((row[2], row[3], row[4], row[5]))

    eq_curve = [50.0]
    for hdf in df.partition_by("open_ts_ms", maintain_order=True):
        ts = int(hdf["open_ts_ms"][0])
        hour_ms = (ts // 3_600_000) * 3_600_000
        rows = {r["symbol"]: r for r in hdf.to_dicts()}

        for sym in list(engine.positions.keys()):
            if sym not in rows:
                continue
            r = rows[sym]
            pos = engine.positions[sym]
            engine.apply_hourly_funding(sym, float(r["close"]), float(r["funding_rate"]) / 8.0)
            bars = sub_15m.get((sym, hour_ms)) or [(r["open"], r["high"], r["low"], r["close"])]
            closed = False
            for _, hi, lo, _ in bars:
                hit_sl = (lo <= pos.stop_loss_price) if pos.direction == 1 else (hi >= pos.stop_loss_price)
                hit_tp = (hi >= pos.take_profit_price) if pos.direction == 1 else (lo <= pos.take_profit_price)
                if hit_sl or hit_tp:
                    px = pos.stop_loss_price if hit_sl else pos.take_profit_price
                    engine.close_position(sym, px, ts, "STOP_LOSS" if hit_sl else "TAKE_PROFIT", is_maker=(hit_tp and not hit_sl))
                    closed = True
                    break
            if not closed and ts >= pos.max_hold_ts_ms:
                engine.close_position(sym, float(r["close"]), ts, "MAX_HOLD_36H", is_maker=False)

        if len(engine.positions) < 2 and engine.equity_usd >= 37.5:
            cands = []
            for sym, r in rows.items():
                if sym in engine.positions or r["hours_since_listing"] < 6.0:
                    continue
                pl_i, ps_i = float(r["p_long"]), float(r["p_short"])
                if pl_i >= conf_thr and pl_i > ps_i and r["hours_since_listing"] <= 24.0 * 16.0:
                    cands.append((pl_i, sym, 1, r))
                elif ps_i >= conf_thr and ps_i > pl_i and r["funding_rate"] >= -0.0008:
                    cands.append((ps_i, sym, -1, r))
            cands.sort(key=lambda x: x[0], reverse=True)
            for _, sym, direction, r in cands[: 2 - len(engine.positions)]:
                px = float(r["close"])
                atr_pct = max(float(r["atr_1h_norm"]), 0.015)
                tp_d = min(max(4.0 * atr_pct, 0.10), 0.25)
                sl_d = min(max(2.0 * atr_pct, 0.05), 0.12)
                notional = float(np.clip(0.28 * engine.equity_usd, 11.0, 15.0))
                sz = round(notional / px, 4)
                engine.open_position(
                    symbol=sym, direction=direction, size_contracts=sz, fill_price=px,
                    stop_loss_pct=sl_d, take_profit_pct=tp_d, ts_ms=ts, holding_max_hours=36, is_maker=False,
                )
        eq_curve.append(engine.equity_usd)

    eq_arr = np.array(eq_curve, dtype=np.float64)
    peaks = np.maximum.accumulate(eq_arr)
    max_dd = float(np.max((peaks - eq_arr) / np.maximum(peaks, 1e-9)) * 100.0)
    trades = engine.closed_trades
    wins = [t for t in trades if t["net_pnl_usd"] > 0]
    losses = [t for t in trades if t["net_pnl_usd"] <= 0]
    gw = sum(t["net_pnl_usd"] for t in wins)
    gl = abs(sum(t["net_pnl_usd"] for t in losses))
    return {
        "conf_thr": conf_thr,
        "final_equity_usd": round(engine.equity_usd, 2),
        "total_return_pct": round((engine.equity_usd / 50.0 - 1.0) * 100.0, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "total_trades": len(trades),
        "win_rate_pct": round((len(wins) / len(trades) * 100.0) if trades else 0.0, 1),
        "profit_factor": round(gw / gl if gl > 1e-9 else (99.0 if gw > 0 else 0.0), 2),
    }


def main(data_dir: Path = Path("data/new_listings_60d"), out_dir: Path = Path("artifacts/s02_trajectory_gru")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entrenando TrajectoryGRU en device={device}")

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    df_1h = pl.read_parquet(data_dir / "listings_1h.parquet")
    df_15m_path = data_dir / "listings_15m.parquet"
    df_15m = pl.read_parquet(df_15m_path) if df_15m_path.exists() else None
    df_fund = pl.read_parquet(data_dir / "listings_funding.parquet")
    df_btc = pl.read_parquet(data_dir / "btc_1h_2023_2026.parquet")

    df_feat = build_trajectory_features_1h(df_1h, df_btc, df_fund, manifest)
    y_all = label_atr_triple_barrier_3class(df_feat)
    X_win, y_win, ob_win, row_idx = build_sequence_windows(df_feat, y_all, seq_len=32)

    ts_2026_ms = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    embargo_ms = 60 * 86_400_000
    tr_mask = ob_win < (ts_2026_ms - embargo_ms)
    oos_mask = ob_win >= ts_2026_ms

    # Normalización causal usando únicamente Train (media y std por feature)
    X_tr = X_win[tr_mask]
    mu = X_tr.mean(axis=(0, 1), keepdims=True)
    sd = np.maximum(X_tr.std(axis=(0, 1), keepdims=True), 1e-4)
    X_tr_n = np.clip((X_tr - mu) / sd, -8.0, 8.0)
    X_oos_n = np.clip((X_win[oos_mask] - mu) / sd, -8.0, 8.0)

    y_tr = y_win[tr_mask]
    print(f"Ventanas Train: {len(X_tr_n)} (CASH={(y_tr==0).mean():.2%}, LONG={(y_tr==1).mean():.2%}, SHORT={(y_tr==2).mean():.2%}) | OOS 2026: {len(X_oos_n)}")

    ds = TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(y_tr))
    dl = DataLoader(ds, batch_size=512, shuffle=True, drop_last=False)

    model = TrajectoryGRU(n_features=len(TRAJ_FEATURE_COLS)).to(device)
    weights = torch.tensor([0.55, 1.0, 1.0], device=device, dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    use_amp = device.type == "cuda"

    for ep in range(1, 21):
        model.train()
        tot_loss = 0.0
        for bx, by in dl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(bx)
                loss = crit(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item()) * len(bx)
        sched.step()
        if ep in (1, 5, 10, 15, 20):
            print(f"  Epoch {ep:02d}/20 | loss={tot_loss / len(X_tr_n):.4f}")

    model.eval()
    probs_list = []
    with torch.no_grad():
        for start in range(0, len(X_oos_n), 1024):
            bx = torch.from_numpy(X_oos_n[start : start + 1024]).to(device)
            pr = torch.softmax(model(bx).float(), dim=-1).cpu().numpy()
            probs_list.append(pr)
    probs_oos = np.concatenate(probs_list, axis=0)

    # Mapear probabilidades al DataFrame OOS completo
    oos_row_global = row_idx[oos_mask]
    df_with_idx = df_feat.with_row_index("_g_idx")
    oos_df = df_with_idx.filter(pl.col("onboard_ms") >= ts_2026_ms)
    g_to_local = {int(g): l for l, g in enumerate(oos_df["_g_idx"].to_list())}
    probs_by_local: dict[int, tuple[float, float, float]] = {}
    for g_idx, pr in zip(oos_row_global, probs_oos):
        loc = g_to_local.get(int(g_idx))
        if loc is not None:
            probs_by_local[loc] = (float(pr[0]), float(pr[1]), float(pr[2]))

    results = []
    for thr in (0.45, 0.50, 0.55, 0.60, 0.65):
        r = simulate_50usd_gru_oos(oos_df.drop("_g_idx"), probs_by_local, df_15m, conf_thr=thr)
        results.append(r)
        print("OOS 2026 TrajectoryGRU:", r)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "mu": mu.squeeze(),
            "sd": sd.squeeze(),
            "features": TRAJ_FEATURE_COLS,
            "oos_results": results,
        },
        out_dir / "trajectory_gru_s02.pt",
    )
    (out_dir / "oos_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
