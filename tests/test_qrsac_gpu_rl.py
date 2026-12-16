"""Tests de cero fuga temporal en 4h, contabilidad RL exacta y smoke-test end-to-end QR-SAC."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

from thermos.features.quant_factors_4h import (
    QUANT_4H_FEATURE_COLS,
    build_4h_quant_panel,
    export_4h_tensors,
)
from thermos.rl.gpu_portfolio_env import GPUPortfolioEnv
from thermos.rl.qrsac_network import (
    QuantileCriticEnsemble,
    SimplexActor,
    compute_risk_averse_q,
    quantile_huber_loss,
)


def test_4h_factors_zero_lookahead() -> None:
    n_hours = 24 * 60
    t0 = 1704067200000  # 2024-01-01 00:00:00 UTC
    rows = []
    for sym, base in [("BTCUSDT", 50000.0), ("ETHUSDT", 2500.0), ("SOLUSDT", 100.0)]:
        for i in range(n_hours):
            ts = t0 + (i + 1) * 3_600_000 - 1
            px = base * (1.0 + 0.0003 * i + 0.015 * ((i % 7) - 3) / 10.0)
            vol = 1000.0 + i
            rows.append(
                {
                    "symbol": sym,
                    "open_ts_ms": t0 + i * 3_600_000,
                    "close_ts_ms": ts,
                    "open": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "volume": vol,
                    "taker_buy_volume": vol * 0.52,
                    "sum_open_interest": 100_000.0 + 10.0 * i,
                    "sum_taker_ls_vol_ratio": 1.0 + 0.05 * ((i % 5) - 2),
                    "dvol_close": 55.0 + (i % 10),
                    "usdc_usdt_price": 1.0,
                    "funding_interval_hours": 1,
                    "funding_rate": 0.00005,
                }
            )
    df_orig = pl.DataFrame(rows)
    cutoff_ms = t0 + 24 * 45 * 3_600_000
    df_pert = df_orig.with_columns(
        pl.when(pl.col("close_ts_ms") > cutoff_ms).then(pl.col("close") * 3.0).otherwise(pl.col("close")).alias("close")
    )

    p_orig = build_4h_quant_panel(df_orig).filter(pl.col("close_ts_ms") <= cutoff_ms).sort(["symbol", "bar_4h_id"])
    p_pert = build_4h_quant_panel(df_pert).filter(pl.col("close_ts_ms") <= cutoff_ms).sort(["symbol", "bar_4h_id"])

    assert len(QUANT_4H_FEATURE_COLS) == 30
    assert p_orig.height == p_pert.height
    for col in QUANT_4H_FEATURE_COLS:
        a = p_orig[col].fill_null(0.0).to_numpy()
        b = p_pert[col].fill_null(0.0).to_numpy()
        assert np.allclose(a, b, atol=1e-12), f"Fuga temporal detectada en factor 4h {col}"


def test_env_fee_and_funding_math() -> None:
    t_len, n_assets, n_feat = 40, 3, 30
    features = torch.zeros((t_len, n_assets, n_feat), dtype=torch.float32)
    exec_ret = torch.zeros((t_len, n_assets), dtype=torch.float32)
    exec_fund = torch.zeros((t_len, n_assets), dtype=torch.float32)

    # Barra 23 (= lookback-1): BTC sube +2.0% y tiene funding positivo +0.10% (long paga)
    exec_ret[23, 0] = 0.0200
    exec_fund[23, 0] = 0.0010

    env = GPUPortfolioEnv(
        features=features,
        exec_ret=exec_ret,
        exec_fund=exec_fund,
        num_envs=1,
        lookback=24,
        c_rt=0.0020,  # 20 bps round-trip = 10 bps por lado
        deadband=0.03,
        train_mode=False,
        device="cpu",
    )
    env.reset_all()
    # De 100% Cash [1,0,0,0] a 100% BTC [0,1,0,0]:
    # Fee entrada = 0.0010 * 1.0 = 0.0010; Bruto = 0.0200 - 0.0010 = 0.0190; Neto = 0.0180
    w_btc = torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    _, _, _, _, info1 = env.step(w_btc)
    assert np.isclose(float(info1["port_net"].item()), 0.0180, atol=1e-6)

    # Deadband: un micro-cambio de 1% (<3%) no rebalancea ni cobra fee
    w_micro = torch.tensor([[0.01, 0.99, 0.0, 0.0]], dtype=torch.float32)
    _, _, _, _, info2 = env.step(w_micro)
    assert np.isclose(float(info2["port_net"].item()), 0.0, atol=1e-7)

    # Salida total a Cash [1,0,0,0]: cobra fee salida 10 bps = -0.0010
    w_cash = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    _, _, _, _, info3 = env.step(w_cash)
    assert np.isclose(float(info3["port_net"].item()), -0.0010, atol=1e-6)


def test_env_branchless_reset_and_shapes() -> None:
    torch.manual_seed(7)
    features = torch.randn((120, 3, 30), dtype=torch.float32)
    exec_ret = torch.randn((120, 3), dtype=torch.float32) * 0.01
    exec_fund = torch.zeros((120, 3), dtype=torch.float32)

    env = GPUPortfolioEnv(
        features=features,
        exec_ret=exec_ret,
        exec_fund=exec_fund,
        num_envs=16,
        lookback=24,
        train_mode=True,
        min_ep_len=10,
        max_ep_len=25,
        device="cpu",
    )
    win, port = env.reset_all()
    assert win.shape == (16, 24, 3, 30)
    assert port.shape == (16, 8)

    saw_reset = False
    for _ in range(40):
        logits = torch.randn((16, 4))
        w = torch.softmax(logits, dim=-1)
        win, port, rew, done, info = env.step(w)
        assert torch.isfinite(win).all()
        assert torch.isfinite(port).all()
        assert torch.isfinite(rew).all()
        assert torch.isfinite(info["curr_port_state"]).all()
        assert torch.isfinite(info["next_port_state_trans"]).all()
        if bool(done.any().item()):
            saw_reset = True
    assert saw_reset


def test_qrsac_forward_and_loss_finite() -> None:
    torch.manual_seed(42)
    win = torch.randn((12, 24, 3, 30), dtype=torch.float32)
    port = torch.randn((12, 8), dtype=torch.float32)

    actor = SimplexActor(n_assets=3, n_features=30, lookback=24)
    critic = QuantileCriticEnsemble(n_assets=3, n_features=30, lookback=24, n_critics=4, n_quantiles=32)

    w, log_prob = actor(win, port, deterministic=False)
    assert w.shape == (12, 4)
    assert torch.allclose(w.sum(dim=-1), torch.ones(12), atol=1e-5)
    assert (w >= 0.0).all()
    assert torch.isfinite(log_prob).all()

    q_pred = critic(win, port, w.detach())
    assert q_pred.shape == (12, 4, 32)
    taus = (torch.arange(32, dtype=torch.float32) + 0.5) / 32.0
    target_q = torch.randn((12, 32), dtype=torch.float32)

    c_loss = quantile_huber_loss(q_pred, target_q, taus)
    assert torch.isfinite(c_loss)
    c_loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in critic.parameters())

    w_pi, log_prob_pi = actor(win, port, deterministic=False)
    q_pi = critic(win, port, w_pi)
    a_loss = (0.1 * log_prob_pi - compute_risk_averse_q(q_pi)).mean()
    assert torch.isfinite(a_loss)
    a_loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in actor.parameters())


def test_train_smoke_cpu(tmp_path: Path) -> None:
    # Generar dataset sintético 4h de 420 barras y correr --smoke-test en CPU
    rng = np.random.default_rng(123)
    t_len = 420
    n_assets = 3
    n_feat = 30
    ts0 = 1704067200000
    timestamps_ms = ts0 + np.arange(t_len, dtype=np.int64) * 14_400_000
    features = rng.normal(0.0, 1.0, size=(t_len, n_assets, n_feat)).astype(np.float32)
    exec_ret = rng.normal(0.0005, 0.015, size=(t_len, n_assets)).astype(np.float32)
    exec_fund = np.full((t_len, n_assets), 0.00002, dtype=np.float32)
    close_prices = np.cumprod(1.0 + exec_ret, axis=0).astype(np.float32) * 1000.0

    npz_path = tmp_path / "synth_4h.npz"
    np.savez_compressed(
        npz_path,
        timestamps_ms=timestamps_ms,
        symbols=np.array(["BTCUSDT", "ETHUSDT", "SOLUSDT"]),
        feature_names=np.array(QUANT_4H_FEATURE_COLS),
        features=features,
        exec_ret=exec_ret,
        exec_fund=exec_fund,
        close_prices=close_prices,
    )

    out_dir = tmp_path / "smoke_out"
    cmd = [
        sys.executable,
        "-m",
        "thermos.rl.train_qrsac_walkforward",
        "--data",
        str(npz_path),
        "--out-dir",
        str(out_dir),
        "--device",
        "cpu",
        "--smoke-test",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Smoke test falló:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    summary_file = out_dir / "oos_audit_summary.json"
    assert summary_file.exists()
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    assert "qrsac_20bps" in summary["stitched_oos"]
    assert "buy_and_hold_ew" in summary["stitched_oos"]
    assert (out_dir / "progress.jsonl").exists()
    # Prevenir warning unused import si export_4h_tensors no se usa directo aquí
    assert callable(export_4h_tensors)
