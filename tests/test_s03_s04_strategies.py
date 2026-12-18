"""Tests unitarios de Estrategias S03 (Market-Neutral) y S04 (Funding Extremo)."""

from __future__ import annotations

from pathlib import Path

from thermos.execution.s03_market_neutral_runner import (
    MarketNeutralShadowRunner,
    rank_market_neutral_candidates,
)
from thermos.execution.s04_funding_extreme_runner import (
    FundingExtremeShadowRunner,
    scan_extreme_funding_anomalies,
)


def _mock_meta_4() -> list:
    return [
        {
            "universe": [
                {"name": "AAA"}, {"name": "BBB"}, {"name": "CCC"}, {"name": "DDD"},
                {"name": "TRUMP"},
            ]
        },
        [
            {"markPx": "10", "dayNtlVlm": "10000000", "openInterest": "500000", "funding": "0.00001"},
            {"markPx": "10", "dayNtlVlm": "10000000", "openInterest": "500000", "funding": "0.00001"},
            {"markPx": "10", "dayNtlVlm": "10000000", "openInterest": "500000", "funding": "0.00001"},
            {"markPx": "10", "dayNtlVlm": "10000000", "openInterest": "500000", "funding": "0.00001"},
            {"markPx": "5", "oraclePx": "5.01", "dayNtlVlm": "8000000", "openInterest": "1000000", "funding": "-0.00015"},
        ],
    ]


def test_s03_market_neutral_ranking_and_cycle(tmp_path: Path) -> None:
    meta = _mock_meta_4()
    candles = {
        "AAA": [{"c": str(10.0 * (1.003 ** i))} for i in range(80)],
        "BBB": [{"c": str(10.0 * (1.001 ** i))} for i in range(80)],
        "CCC": [{"c": str(10.0 * (0.999 ** i))} for i in range(80)],
        "DDD": [{"c": str(10.0 * (0.997 ** i))} for i in range(80)],
    }
    ranked = rank_market_neutral_candidates(meta, candles)
    assert ranked[0]["coin"] == "AAA"
    assert ranked[-1]["coin"] == "DDD"

    snap = {c: {"mid": 10.0, "funding_1h": 0.00001} for c in ("AAA", "BBB", "CCC", "DDD")}
    r = MarketNeutralShadowRunner(out_dir=tmp_path, initial_equity_usd=100.0, legs_per_side=2)
    rec = r.run_cycle(meta_raw=meta, candles_1h=candles, snap=snap, now_ts_ms=1797504000000)
    assert set(rec["open_positions"]) == {"AAA", "BBB", "CCC", "DDD"}
    assert rec["open_positions_detail"]["AAA"]["direction"] == "LONG"
    assert rec["open_positions_detail"]["DDD"]["direction"] == "SHORT"


def test_s04_funding_extreme_scan_and_cycle(tmp_path: Path) -> None:
    meta = _mock_meta_4()
    anomalies = scan_extreme_funding_anomalies(meta)
    assert len(anomalies) == 1
    assert anomalies[0]["coin"] == "TRUMP"
    assert anomalies[0]["direction"] == 1
    assert anomalies[0]["signal"] == "LONG_SQUEEZE"

    r = FundingExtremeShadowRunner(out_dir=tmp_path, initial_equity_usd=100.0)
    rec = r.run_cycle(meta_raw=meta, now_ts_ms=1797504000000)
    assert rec["open_positions"] == ["TRUMP"]
    assert rec["open_positions_detail"]["TRUMP"]["direction"] == "LONG"
