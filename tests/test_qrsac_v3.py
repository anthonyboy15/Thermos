"""Tests de QR-SAC v3 compacto: arquitectura Meta-Alpha, cotas asimétricas [-0.75, +2.0] y smoke-test."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from thermos.features.quant_factors_4h import QUANT_4H_V2_FEATURE_COLS
from thermos.rl.qrsac_network import quantile_huber_loss
from thermos.rl.qrsac_v3 import (
    META_BASE_FEATURE_NAMES,
    AsymmetricLeverageActor,
    CompactBatchedCriticEnsemble,
    compute_tqc_certainty_scale,
    make_cash_action,
)
from thermos.rl.train_qrsac_v3 import select_meta_features


def test_qrsac_v3_compact_and_asymmetric_bounds() -> None:
    torch.manual_seed(17)
    win = torch.randn((10, 1, 3, 14), dtype=torch.float32)
    port = torch.randn((10, 8), dtype=torch.float32)

    actor = AsymmetricLeverageActor(n_assets=3, n_features=14, max_long=2.0, max_short=0.75, max_leverage=2.5)
    critic = CompactBatchedCriticEnsemble(n_assets=3, n_features=14, n_critics=4, n_quantiles=32)

    # Confirmar compacidad (< 80k parámetros por red)
    n_actor_params = sum(p.numel() for p in actor.parameters())
    assert n_actor_params < 80_000, f"Actor demasiado grande: {n_actor_params}"

    w_target, a_sq, log_prob = actor(win, port, deterministic=False)
    assert w_target.shape == (10, 3)
    assert (w_target >= -0.75 - 1e-5).all()
    assert (w_target <= 2.0 + 1e-5).all()
    assert (torch.abs(w_target).sum(dim=-1) <= 2.5 + 1e-5).all()
    assert a_sq.shape == (10, 3)
    assert (a_sq >= -1.0).all() and (a_sq <= 1.0).all()
    assert torch.isfinite(log_prob).all()

    enc = critic.encode(win, port)
    q_pred = critic.forward_from_enc(enc, a_sq.detach())
    assert q_pred.shape == (10, 4, 32)
    q_cash = critic.forward_from_enc(enc, make_cash_action(a_sq.detach()))
    cert = compute_tqc_certainty_scale(q_pred, q_cash)
    assert cert.shape == (10,)
    assert ((cert >= 0.0) & (cert <= 1.0)).all()
    taus = (torch.arange(32, dtype=torch.float32) + 0.5) / 32.0
    c_loss = quantile_huber_loss(q_pred, torch.randn((10, 32)), taus)
    assert torch.isfinite(c_loss)
    c_loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in critic.parameters())


def test_select_meta_features_and_train_v3_smoke_cpu(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    t_len, n_assets, n_feat = 460, 3, len(QUANT_4H_V2_FEATURE_COLS)
    ts0 = 1704067200000
    timestamps_ms = ts0 + np.arange(t_len, dtype=np.int64) * 14_400_000
    features = rng.normal(0.0, 1.0, size=(t_len, n_assets, n_feat)).astype(np.float32)
    exec_ret = rng.normal(0.0002, 0.015, size=(t_len, n_assets)).astype(np.float32)
    exec_fund = np.full((t_len, n_assets), 0.00002, dtype=np.float32)
    close_prices = np.cumprod(1.0 + exec_ret, axis=0).astype(np.float32) * 1000.0
    aux_ret_6b = rng.normal(0.0, 0.02, size=(t_len, n_assets)).astype(np.float32)
    aux_ret_18b = rng.normal(0.0, 0.04, size=(t_len, n_assets)).astype(np.float32)

    meta_sel = select_meta_features(features, QUANT_4H_V2_FEATURE_COLS)
    assert meta_sel.shape == (t_len, n_assets, len(META_BASE_FEATURE_NAMES))

    npz_path = tmp_path / "synth_4h_v3.npz"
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
    )

    out_dir = tmp_path / "smoke_v3_out"
    cmd = [
        sys.executable,
        "-m",
        "thermos.rl.train_qrsac_v3",
        "--data",
        str(npz_path),
        "--out-dir",
        str(out_dir),
        "--device",
        "cpu",
        "--smoke-test",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Smoke v3 falló:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    summary = json.loads((out_dir / "oos_audit_summary.json").read_text(encoding="utf-8"))
    assert "qrsac_v3_20bps" in summary["stitched_oos"]
    assert "qrsac_v3_50usd_min10_5" in summary["stitched_oos"]
    assert "lgbm_long_short_1x" in summary["stitched_oos"]
    assert "trend_btc_confirm_flex_2x" in summary["stitched_oos"]
    assert "buy_and_hold_ew" in summary["stitched_oos"]
