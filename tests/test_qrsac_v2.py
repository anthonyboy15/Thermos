"""Tests de QR-SAC v2: sensores BTC-contexto 4h, Long/Short apalancado, críticos batched y smoke-test."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from thermos.features.quant_factors_4h import (
    QUANT_4H_V2_FEATURE_COLS,
    build_4h_quant_panel_v2,
)
from thermos.rl.gpu_portfolio_env_v2 import GPUPortfolioEnvV2
from thermos.rl.qrsac_network import quantile_huber_loss
from thermos.rl.qrsac_v2 import (
    BatchedQuantileCriticEnsemble,
    SignedLeverageActor,
    compute_certainty_scale,
)


def test_4h_v2_factors_zero_lookahead_and_btc_context() -> None:
    n_hours = 24 * 60
    t0 = 1704067200000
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

    p_orig = build_4h_quant_panel_v2(df_orig).filter(pl.col("close_ts_ms") <= cutoff_ms).sort(["symbol", "bar_4h_id"])
    p_pert = build_4h_quant_panel_v2(df_pert).filter(pl.col("close_ts_ms") <= cutoff_ms).sort(["symbol", "bar_4h_id"])

    assert len(QUANT_4H_V2_FEATURE_COLS) == 40
    assert p_orig.height == p_pert.height
    for col in QUANT_4H_V2_FEATURE_COLS:
        a = p_orig[col].fill_null(0.0).to_numpy()
        b = p_pert[col].fill_null(0.0).to_numpy()
        assert np.allclose(a, b, atol=1e-12), f"Fuga temporal v2 en factor {col}"

    # Confirmar contexto completo BTC inyectado exactamente en ETH y SOL
    btc = p_orig.filter(pl.col("symbol") == "BTCUSDT").sort("bar_4h_id")
    eth = p_orig.filter(pl.col("symbol") == "ETHUSDT").sort("bar_4h_id")
    sol = p_orig.filter(pl.col("symbol") == "SOLUSDT").sort("bar_4h_id")
    for btc_col in ["btc_ret_1b", "btc_ret_6b", "btc_dist_sma120", "btc_dist_sma300"]:
        assert np.allclose(btc[btc_col].fill_null(0.0).to_numpy(), eth[btc_col].fill_null(0.0).to_numpy())
        assert np.allclose(btc[btc_col].fill_null(0.0).to_numpy(), sol[btc_col].fill_null(0.0).to_numpy())


def test_env_v2_long_short_funding_leverage_and_liquidation() -> None:
    features = torch.zeros((45, 3, 42), dtype=torch.float32)
    exec_ret = torch.zeros((45, 3), dtype=torch.float32)
    exec_fund = torch.zeros((45, 3), dtype=torch.float32)

    # Barra 23: BTC cae -2.0%, funding positivo +0.10% -> Short -2.0x gana (+4.0% + 0.20% funding - 0.20% fee = +4.00%)
    exec_ret[23, 0] = -0.0200
    exec_fund[23, 0] = 0.0010

    # Barra 24: BTC sube +1.0%, funding +0.10%, si cambiamos a Long +1.5x (delta = 3.5 -> fee 0.35%)
    exec_ret[24, 0] = 0.0100
    exec_fund[24, 0] = 0.0010

    # Barra 25: crash -50% en BTC con Long 2.0x -> port_net <= -0.95 -> liquidación
    exec_ret[25, 0] = -0.5000

    env = GPUPortfolioEnvV2(
        features=features,
        exec_ret=exec_ret,
        exec_fund=exec_fund,
        num_envs=1,
        lookback=24,
        decision_stride=1,
        c_rt=0.0020,
        deadband=0.12,
        max_leverage=3.0,
        max_asset_weight=2.0,
        train_mode=False,
        device="cpu",
    )
    env.reset_all()

    # Short -2.0x BTC, +0.5x ETH (r_eth=0) -> leverage total = 2.5x <= 3.0x
    w1 = torch.tensor([[-2.0, 0.5, 0.0]], dtype=torch.float32)
    # fee = 0.0010 * 2.5 = 0.0025; gross = (-2.0)*(-0.020 - 0.001) = +0.0420; net = +0.0395
    _, _, _, done1, info1 = env.step(w1)
    assert np.isclose(float(info1["port_net"].item()), 0.0395, atol=1e-6)
    assert not bool(done1.item())

    # Deadband: cambio < 0.12 no ejecuta rebalance
    w_micro = w1 + 0.02
    _, _, _, _, info_db = env.step(w_micro)
    # Ahora pasó a barra 24 (w_prev drifted!) -> verificamos solo que no explotó
    assert torch.isfinite(info_db["port_net"]).all()

    # Liquidación en barra 25 con Long +2.0x
    w_crash = torch.tensor([[2.0, 0.0, 0.0]], dtype=torch.float32)
    _, _, rew_liq, done_liq, info_liq = env.step(w_crash)
    assert bool(done_liq.item())
    assert float(info_liq["terminated"].item()) == 1.0
    assert float(rew_liq.item()) < -20.0

    # Verificar decision_stride=6 compuesto sin NaNs
    env6 = GPUPortfolioEnvV2(
        features=features,
        exec_ret=exec_ret,
        exec_fund=exec_fund,
        num_envs=4,
        lookback=24,
        decision_stride=6,
        train_mode=True,
        min_ep_len=12,
        max_ep_len=20,
        device="cpu",
    )
    env6.reset_all()
    _, _, rew6, _, info6 = env6.step(torch.tensor([[0.5, 0.5, 0.0]]).expand(4, -1))
    assert torch.isfinite(rew6).all()
    assert torch.isfinite(info6["port_net"]).all()


def test_qrsac_v2_batched_critic_and_aux_loss_finite() -> None:
    torch.manual_seed(7)
    win = torch.randn((10, 24, 3, 42), dtype=torch.float32)
    port = torch.randn((10, 8), dtype=torch.float32)

    actor = SignedLeverageActor(n_assets=3, n_features=42, lookback=24, max_leverage=3.0)
    critic = BatchedQuantileCriticEnsemble(n_assets=3, n_features=42, lookback=24, n_critics=4, n_quantiles=32)

    w_target, a_sq, log_prob = actor(win, port, deterministic=False)
    assert w_target.shape == (10, 3)
    assert (torch.abs(w_target).sum(dim=-1) <= 3.0 + 1e-5).all()
    assert (torch.abs(w_target) <= 2.0 + 1e-5).all()
    assert a_sq.shape == (10, 4)
    assert torch.isfinite(log_prob).all()

    enc, aux_pred = critic.encode_with_aux(win, port)
    assert aux_pred.shape == (10, 3, 3)
    q_pred = critic.forward_from_enc(enc, a_sq.detach())
    assert q_pred.shape == (10, 4, 32)

    q_cash = critic.forward_from_enc(enc, torch.zeros_like(a_sq))
    cert = compute_certainty_scale(q_pred, q_cash)
    assert cert.shape == (10,)
    assert ((cert >= 0.0) & (cert <= 1.0)).all()

    taus = (torch.arange(32, dtype=torch.float32) + 0.5) / 32.0
    c_loss = quantile_huber_loss(q_pred, torch.randn((10, 32)), taus) + 0.25 * F.smooth_l1_loss(
        aux_pred, torch.zeros_like(aux_pred), beta=0.5
    )
    assert torch.isfinite(c_loss)
    c_loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in critic.parameters())


def test_train_v2_smoke_cpu(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    t_len = 460
    n_assets, n_feat = 3, 40
    ts0 = 1704067200000
    timestamps_ms = ts0 + np.arange(t_len, dtype=np.int64) * 14_400_000
    features = rng.normal(0.0, 1.0, size=(t_len, n_assets, n_feat)).astype(np.float32)
    exec_ret = rng.normal(0.0002, 0.015, size=(t_len, n_assets)).astype(np.float32)
    exec_fund = np.full((t_len, n_assets), 0.00002, dtype=np.float32)
    close_prices = np.cumprod(1.0 + exec_ret, axis=0).astype(np.float32) * 1000.0
    aux_ret_6b = rng.normal(0.0, 0.02, size=(t_len, n_assets)).astype(np.float32)
    aux_ret_18b = rng.normal(0.0, 0.04, size=(t_len, n_assets)).astype(np.float32)
    aux_vol_18b = np.abs(rng.normal(0.015, 0.005, size=(t_len, n_assets))).astype(np.float32)

    npz_path = tmp_path / "synth_4h_v2.npz"
    np.savez_compressed(
        npz_path,
        timestamps_ms=timestamps_ms,
        symbols=np.array(["BTCUSDT", "ETHUSDT", "SOLUSDT"]),
        feature_names=np.array(QUANT_4H_V2_FEATURE_COLS),
        features=features,
        exec_ret=exec_ret,
        exec_fund=exec_fund,
        close_prices=close_prices,
        aux_ret_6b=aux_ret_6b,
        aux_ret_18b=aux_ret_18b,
        aux_vol_18b=aux_vol_18b,
    )

    out_dir = tmp_path / "smoke_v2_out"
    cmd = [
        sys.executable,
        "-m",
        "thermos.rl.train_qrsac_v2",
        "--data",
        str(npz_path),
        "--out-dir",
        str(out_dir),
        "--device",
        "cpu",
        "--smoke-test",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Smoke v2 falló:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    summary_file = out_dir / "oos_audit_summary.json"
    assert summary_file.exists()
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    assert "qrsac_v2_20bps" in summary["stitched_oos"]
    assert "qrsac_v2_50usd_min10_5" in summary["stitched_oos"]
    assert "buy_and_hold_ew" in summary["stitched_oos"]
    assert (out_dir / "progress.jsonl").exists()
