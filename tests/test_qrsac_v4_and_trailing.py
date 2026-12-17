"""Tests Bloque 3: QR-SAC v4 In-Env Shield, Universo Top-2 ($50 USDC) y Trailing SL / Funding Guard."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from thermos.execution.hyperliquid_oms import HyperliquidOMS, OMSConfig
from thermos.features.cross_sectional_universe import select_top_k_for_micro_capital
from thermos.features.quant_factors_4h import QUANT_4H_V2_FEATURE_COLS
from thermos.rl.gpu_portfolio_env_v2 import GPUPortfolioEnvV2
from thermos.rl.train_qrsac_v4 import BLOQUE12_EXTRA_FEATURE_NAMES


def test_top2_micro_capital_and_in_env_btc_shield() -> None:
    w6 = torch.tensor([[0.8, 0.5, 0.3, -0.2, 0.1, 0.05], [0.09, 0.08, 0.07, 0.0, 0.0, 0.0]], dtype=torch.float32)
    w_top2 = select_top_k_for_micro_capital(w6, top_k=2, min_notional_weight=0.21, max_single_weight=1.5)
    assert int((w_top2[0].abs() > 1e-6).sum().item()) <= 2
    assert (w_top2[0][w_top2[0].abs() > 1e-6].abs() >= 0.21).all()
    # Segundo caso: bruto 0.24 fragmentado -> concentra en el líder >= 0.21
    assert int((w_top2[1].abs() > 1e-6).sum().item()) == 1
    assert float(w_top2[1].abs().max().item()) >= 0.23

    # In-env BTC shield: bear (b120 < 0, b300 < 0) bloquea Longs a 0
    feat = torch.zeros((30, 3, 20), dtype=torch.float32)
    sma = torch.tensor([[-0.05, -0.05]] * 30, dtype=torch.float32)
    ret = torch.full((30, 3), 0.02, dtype=torch.float32)
    fund = torch.zeros((30, 3), dtype=torch.float32)
    env = GPUPortfolioEnvV2(
        features=feat,
        exec_ret=ret,
        exec_fund=fund,
        num_envs=2,
        lookback=1,
        decision_stride=1,
        train_mode=False,
        btc_regime_shield=True,
        btc_sma_pair=sma,
        device="cpu",
    )
    env.reset_all()
    _, _, _, _, info = env.step(torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=torch.float32))
    assert float(info["port_net"].abs().max().item()) == 0.0


def test_trailing_sl_l1_and_funding_bleed_guard() -> None:
    oms = HyperliquidOMS(OMSConfig(use_schedule_cancel=False))
    # Sin llegar a +2.5x ATR -> None
    assert oms.compute_trailing_sl_update(True, 100.0, 102.0, 96.0, atr_px=2.0) is None
    # Al llegar a +2.5x ATR (+5.0) -> sube SL a max(100.0, 106.0 - 3.0) = 103.0
    new_sl = oms.compute_trailing_sl_update(True, 100.0, 106.0, 96.0, atr_px=2.0)
    assert new_sl == 103.0
    # Funding bleed >50% APR por 3 barras 4h seguidas
    high_fund = [0.00030, 0.00028, 0.00032]
    assert oms.should_trigger_funding_bleed_exit(high_fund, is_long=True) is True
    assert oms.should_trigger_funding_bleed_exit(high_fund, is_long=False) is False


def test_train_v4_smoke_cpu(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    fnames = list(QUANT_4H_V2_FEATURE_COLS) + list(BLOQUE12_EXTRA_FEATURE_NAMES)
    t_len, n_assets, n_feat = 460, 6, len(fnames)
    ts0 = 1704067200000
    timestamps_ms = ts0 + np.arange(t_len, dtype=np.int64) * 14_400_000
    features = rng.normal(0.0, 1.0, size=(t_len, n_assets, n_feat)).astype(np.float32)
    exec_ret = rng.normal(0.0002, 0.015, size=(t_len, n_assets)).astype(np.float32)
    exec_fund = np.full((t_len, n_assets), 0.00002, dtype=np.float32)
    aux_ret_6b = rng.normal(0.0, 0.02, size=(t_len, n_assets)).astype(np.float32)
    aux_ret_18b = rng.normal(0.0, 0.04, size=(t_len, n_assets)).astype(np.float32)

    npz_path = tmp_path / "synth_4h_v4_6asset.npz"
    np.savez_compressed(
        npz_path,
        timestamps_ms=timestamps_ms,
        symbols=np.array(["BTCUSDT", "ETHUSDT", "SOLUSDT", "LINKUSDT", "AVAXUSDT", "DOGEUSDT"]),
        feature_names=np.array(fnames),
        features=features,
        exec_ret=exec_ret,
        exec_fund=exec_fund,
        aux_ret_6b=aux_ret_6b,
        aux_ret_18b=aux_ret_18b,
    )
    out_dir = tmp_path / "smoke_v4_out"
    cmd = [
        sys.executable, "-m", "thermos.rl.train_qrsac_v4",
        "--data", str(npz_path), "--out-dir", str(out_dir), "--device", "cpu", "--smoke-test",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Smoke v4 falló:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    summary = json.loads((out_dir / "oos_audit_summary_v4.json").read_text(encoding="utf-8"))
    assert "qrsac_v4_maker_8bps" in summary["stitched_oos"]
    assert "qrsac_v4_50usd_maker_top2" in summary["stitched_oos"]
