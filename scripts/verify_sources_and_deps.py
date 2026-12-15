"""Verificación real en vivo de dependencias PyPI, modelos HF y endpoints $0/mes (Ajuste 5)."""

from __future__ import annotations

import importlib.metadata
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

from thermos.data_contract.collectors_derivs import DerivativesCollector, utc_ms
from thermos.data_contract.collectors_macro import DEFAULT_UA, MacroNarrativeCollector


def main() -> int:
    report: dict = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "packages": {},
        "huggingface": {},
        "endpoints": {},
    }

    core_pkgs = [
        "polars",
        "duckdb",
        "numpy",
        "scipy",
        "onnxruntime",
        "tokenizers",
        "hyperliquid-python-sdk",
        "eth-account",
        "httpx",
        "websockets",
        "pydantic",
        "PyYAML",
        "structlog",
        "pytest",
    ]
    for pkg in core_pkgs:
        report["packages"][pkg] = importlib.metadata.version(pkg)
        print(f"[PASS] pkg {pkg}=={report['packages'][pkg]}")

    with httpx.Client(timeout=15.0, headers={"User-Agent": DEFAULT_UA}, follow_redirects=True) as client:
        hf_cfg = client.get("https://huggingface.co/ProsusAI/finbert/raw/main/config.json")
        hf_cfg.raise_for_status()
        cfg_json = hf_cfg.json()
        report["huggingface"]["ProsusAI/finbert"] = {
            "architectures": cfg_json.get("architectures"),
            "id2label": cfg_json.get("id2label"),
        }
        print(f"[PASS] HF ProsusAI/finbert id2label={cfg_json.get('id2label')}")

    derivs = DerivativesCollector(timeout=25.0)
    macro = MacroNarrativeCollector(timeout=25.0)
    try:
        # 1. Binance Vision: metrics 5m, funding 8h, klines 2020 (sin header), klines 2024 (con header), Spot USDCUSDT 2025 (us)
        metrics = derivs.fetch_binance_metrics_day("ETHUSDT", "2024-11-01")
        funding = derivs.fetch_binance_funding_month("ETHUSDT", "2024-10")
        kl_2020 = derivs.fetch_binance_um_klines_month("ETHUSDT", "1h", "2020-10")
        kl_2024 = derivs.fetch_binance_um_klines_month("ETHUSDT", "1h", "2024-10")
        spot_2025 = derivs.fetch_binance_spot_klines_month("USDCUSDT", "1h", "2025-10")
        report["endpoints"]["binance_vision"] = {
            "metrics_2024_11_01_rows": len(metrics),
            "funding_2024_10_rows": len(funding),
            "um_klines_2020_10_rows": len(kl_2020),
            "um_klines_2024_10_rows": len(kl_2024),
            "spot_usdcusdt_2025_10_rows": len(spot_2025),
            "spot_2025_first_ts_ms": spot_2025[0].open_ts_ms,
        }
        print(
            f"[PASS] Binance Vision: metrics={len(metrics)}, funding={len(funding)}, "
            f"kl2020={len(kl_2020)}, kl2024={len(kl_2024)}, usdc2025={len(spot_2025)}"
        )

        # 2. Deribit DVOL BTC & ETH
        dvol_btc = derivs.fetch_deribit_dvol("BTC", utc_ms(2024, 11, 1), utc_ms(2024, 11, 2))
        dvol_eth = derivs.fetch_deribit_dvol("ETH", utc_ms(2024, 11, 1), utc_ms(2024, 11, 2))
        report["endpoints"]["deribit_dvol"] = {"btc_rows": len(dvol_btc), "eth_rows": len(dvol_eth)}
        print(f"[PASS] Deribit DVOL: btc={len(dvol_btc)}, eth={len(dvol_eth)}")

        # 3. Hyperliquid /info (metaAndAssetCtxs, fundingHistory 1h, candleSnapshot)
        meta = derivs.fetch_hyperliquid_meta_and_ctxs()
        universe = {u["name"]: u["szDecimals"] for u in meta[0]["universe"] if u["name"] in ("BTC", "ETH")}
        hl_fund = derivs.fetch_hyperliquid_funding_history("ETH", utc_ms(2024, 11, 1), utc_ms(2024, 11, 2))
        hl_candles = derivs.fetch_hyperliquid_candles("ETH", "4h", utc_ms(2026, 12, 1), utc_ms(2026, 12, 15))
        report["endpoints"]["hyperliquid_info"] = {
            "sz_decimals": universe,
            "funding_1h_rows": len(hl_fund),
            "candles_4h_rows": len(hl_candles),
        }
        print(
            f"[PASS] Hyperliquid /info: szDecimals={universe}, "
            f"funding_1h={len(hl_fund)}, candles_4h={len(hl_candles)}"
        )

        # 4. GDELT 2.0 GKG vía GCS HTTPS
        gkg_url = macro.fetch_latest_gdelt_gkg_url()
        gkg_rows = macro.fetch_gdelt_gkg_slot(gkg_url)
        report["endpoints"]["gdelt_2_0"] = {"gcs_url": gkg_url, "parsed_rows": len(gkg_rows)}
        print(f"[PASS] GDELT 2.0 GKG GCS: url={gkg_url}, rows={len(gkg_rows)}")

        # 5. Wikimedia Pageviews (/user/)
        wiki = macro.fetch_wikimedia_pageviews("Ethereum", "20241101", "20241105")
        report["endpoints"]["wikimedia_pageviews"] = {
            "ethereum_rows": len(wiki),
            "first_available_ts_ms": wiki[0].available_ts_ms,
        }
        print(f"[PASS] Wikimedia Pageviews: rows={len(wiki)}")

        # 6. ForexFactory Calendario Semanal
        ff = macro.fetch_forexfactory_week()
        report["endpoints"]["forexfactory_calendar"] = {"events_count": len(ff)}
        print(f"[PASS] ForexFactory Calendar: events={len(ff)}")

    finally:
        derivs.close()
        macro.close()

    out_path = Path("artifacts/source_verification_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[OK] Reporte guardado en {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
