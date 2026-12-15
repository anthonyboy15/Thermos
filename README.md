# THERMOS — Motor Cuantitativo de Posicionamiento y Sentimiento ($50 USDC)

Sistema cuantitativo determinista de baja rotación diseñado para operar con **$0.00/mes de costo fijo** y desplegarse con **$50.00 USDC reales en Hyperliquid L1 Perpetuos (`ETH-USDC`, `BTC-USDC`)** (jurisdicción LATAM / fuera de EE. UU.).

## Principios Rectores y los 5 Ajustes Obligatorios Incorporados

1. **La Jaula Determinista:** Ningún LLM generativo decide precios, tamaños de posición ni invoca APIs del broker. El módulo NLP (`ProsusAI/finbert` congelado pre-2020 en `onnxruntime` CPU) actúa estrictamente como sensor aislado (`0.000000` *train-serve skew*).
2. **Ajuste 1 — Protección de `min_notional` bajo `DVOL > p90`:** Jamás se divide el presupuesto de riesgo `r = 1.50%` a la mitad cuando `DVOL > p90` (lo que haría caer el nocional debajo de `$10.00` con stops de `3.8%–4.5%`). En régimen de alta volatilidad implícita se endurecen los umbrales de señal (`+0.50` en z-score y múltiplo mínimo de ventaja `3.25x C_RT`), y cualquier orden cuyo nocional cuantizado sea `< $10.50 USDC` se omite limpiamente (`SKIP_TRADE`).
3. **Ajuste 2 — Prohibición de `scheduleCancel` para proteger `normalTpsl` L1:** En Hyperliquid L1, `scheduleCancel` cancela todas las órdenes abiertas incluyendo triggers `tpsl` en espera. Su uso está **bloqueado por diseño** en `hyperliquid_oms.py`. Las entradas usan `IOC` o `ALO` con timeout local corto (`<= 45s`), manteniendo el Stop-Loss `normalTpsl` (`isMarket=True, reduceOnly=True`) persistente en los validadores L1. Al reconectar, solo se cancelan órdenes de entrada con `reduceOnly == False`.
4. **Ajuste 3 — Metas Consistentes de Validación (Fases 1, 2 y 3):**
   - **Fase 1 (Backtest Colab 2020–2026 + Split Hyperliquid 2024–2026):** 100% Taker (`20 bps` RT) y estrés `2x` (`40 bps` RT), `SR_net >= 0.85` (`>= 0.50` en `2x`), `PF >= 1.35`, `MaxDD < 20%`, `DSR >= 0.90` (curtosis de Pearson `fisher=False`), `PBO < 0.15`, lag stress `+15m`.
   - **Fase 2 (Paper / Shadow-Live):** **4–6 semanas** con **$\ge 15\text{--}20$ trades** (acorde a `8–18 trades/mes`), paridad exacta `0.000000` contra replay offline y fiabilidad operacional del 100% ante cortes de red.
   - **Fase 3 ($50.00 USDC Reales):** **$\ge 40\text{--}60$ trades reales** sin violación de *circuit-breakers*, *Implementation Shortfall* `< 5 bps` frente al simulador Taker, PnL neto positivo después de funding horario/comisiones y drawdown dentro de la banda de confianza Monte Carlo de Fase 1.
5. **Ajuste 4 — Núcleo `S1` Puro Primero + `S2` Zero-Shot sin Fuga:**
   - **Paso 1:** Auditar `S1` puro (purga de derivados `ΔOI% + Funding + Taker Ratio` + absorción + escudos de microestructura) evaluando **Long Reversal (`s1_long`) y Short Squeeze (`s1_short`) por separado**.
   - **Paso 2:** Ablación de `S2` usando exclusivamente señales pre-2020 sin re-entrenamiento (`GDELT V2Tone + GCAM + ProsusAI/finbert` zero-shot ortogonalizados contra atención `Wikimedia + volumen GDELT`).
   - El split `2024–2026` modela explícitamente el **funding horario (1h)** de Hyperliquid.
6. **Ajuste 5 — Endpoints y Versiones Verificadas:** Toda ingesta maneja normalización epoch ms/µs (Binance Spot 2025+), auto-detección de headers en `klines` (2020 vs 2024+) y bucket HTTPS directo de GDELT (`storage.googleapis.com/data.gdeltproject.org/gdeltv2/`).

## Instalación Rápida Local

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
.venv/bin/python scripts/verify_sources_and_deps.py
```
