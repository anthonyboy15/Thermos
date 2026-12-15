# THERMOS — Documento Final de Base de Mercado (Fase 1A, Pre-Capa Emocional)

**Fecha:** 2026-12-15  
**Dataset Auditado:** `data/processed/s1_pit_2021_2026.parquet` (`103,680` velas horarias, `2021-06` a `2026-11`, 5.5 años reales, 100% Point-in-Time sin fuga temporal).  
**Costos Aplicados:** `20 bps` round-trip (100% Taker conservador) + estrés `2x` (`40 bps`) + *funding* real (Binance 8h en 2021–2023 y **Hyperliquid 1h horario en 2024–2026**).  
**Regla Rectora:** Ninguna estrategia pasa a producción ni a capa emocional si no supera primero al mercado (*Buy & Hold*) neto de costos y reduce el drawdown de cola.

---

## 1. Enfoques Evaluados y Descartados en Fase 1A (NO-GO)

| Estrategia Descartada | Horizonte | Resultado 2021–2026 (`20 bps`) | Causa Raíz Documentada |
| :--- | :--- | :--- | :--- |
| **`S1 v1`** (Reversión 1h OI + Funding extremo) | 1h–48h | `SR = -0.31` a `-0.83` (2–9 trades) | Filtro `ATR_1h >= 100 bps` eliminó 97% de velas; `z_funding` alto predice continuación alcista, no caída. |
| **`M1`** (Momentum 1h + Trailing Stop `2.5%–4.5%`) | 1h–120h | ETH `-58.8%` (`SR=-0.65`), BTC `-65.1%` (`SR=-1.17`) | Sobreoperación (`485–797` trades) + barrido constante del *trailing stop* ajustado por ruido intradía. |
| **`S1v2`** (Pánico DVOL + OI/Taker) | 1h–48h | ETH `-16.4%` (`SR=-1.42`), BTC `-0.3%` (`8` trades) | Insuficiente masa crítica de eventos y alta vulnerabilidad a cascadas continuadas. |
| **Lado `Short` sistemático** (`DualMA L-S`, `M1_SHORT`) | 1h–1D | Empeoró sistemáticamente Sharpe y MaxDD | Los *bear-market rallies* violentos (+25% en 48h) destruyen posiciones cortas; pasar a `USDC` (*Flat*) domina. |

---

## 2. Benchmark de la Base Ganadora vs. Mercado (*Buy & Hold*)

Al migrar a **cierre diario (`1D`)**, **régimen `Long-Flat` (USDC en mercados bajistas)**, **histéresis (`±1.5%`)**, **confirmación `BTC Lead-Lag` $\to$ `ETH`** y ***Volatility Targeting* causal con Deribit `DVOL`** (`target_vol = 30%`, tope `1.0x`), todos los modelos superaron holgadamente a *Buy & Hold* en los 5.5 años:

### A. Tramo 2021–2023 (Incluye Crash de 2022 `-80%`)

| Modelo | Retorno Neto | Sharpe | Max DD | Cambios | DSR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Buy & Hold* `ETH` (Mercado) | `-27.3%` | `+0.20` | `80.0%` | — | — |
| *Buy & Hold* `BTC` (Mercado) | `-5.2%` | `+0.26` | `78.0%` | — | — |
| `T1 BTC` (`SMA30d + Hist + DVOL`) | `+29.6%` | `+0.69` | `24.9%` | `60` | `0.421` |
| `LL1 ETH` (**`BTC Lead-Lag` $\to$ `ETH`**) | **`+33.1%`** | **`+0.69`** | **`16.4%`** | `54` | `0.425` |
| `HYB ETH` (`ETH + BTC Regime + DVOL`) | **`+36.2%`** | **`+0.77`** | **`16.2%`** | `43` | `0.474` |
| **`PORTAFOLIO 50/50 (BTC-T1 + ETH-HYB)`** | **`+33.5%`** | **`+0.78`** | **`16.9%`** | — | **`0.478`** (`40 bps: SR +0.72`) |

### B. Tramo 2024–2026 (Funding Horario 1h de Hyperliquid)

| Modelo | Retorno Neto | Sharpe | Max DD | Cambios | DSR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Buy & Hold* `ETH` (Mercado) | `-50.5%` | `-0.03` | `70.4%` | — | — |
| *Buy & Hold* `BTC` (Mercado) | `-9.4%` | `+0.16` | `56.2%` | — | — |
| `T1 ETH` (`SMA30d + Hist + DVOL`) | **`+27.2%`** | **`+0.49`** | `28.9%` | `58` | `0.318` |
| `HYB ETH` (`ETH + BTC Regime + DVOL`) | `+2.8%` | `+0.14` | `26.6%` | `57` | `0.143` |
| **`PORTAFOLIO 50/50 (BTC-T1 + ETH-HYB)`** | **`+2.6%`** | **`+0.14`** | **`27.5%`** | — | `0.142` (`40 bps: SR +0.07`) |

### C. Ciclo Completo 2021–2026 (5.5 Años)

| Modelo | Retorno Neto | Sharpe | Max DD | Ventaja vs. Mercado |
| :--- | :---: | :---: | :---: | :---: |
| *Buy & Hold* `ETH` | `-63.0%` | `+0.09` | `80.0%` | Base |
| *Buy & Hold* `BTC` | `-10.4%` | `+0.23` | `78.0%` | Base |
| `T1 ETH` | `+40.6%` | `+0.41` | `28.9%` | **+103.6 pp** sobre ETH |
| `T1 BTC` | `+33.4%` | `+0.39` | `31.2%` | **+43.8 pp** sobre BTC |
| `HYB ETH` (`ETH + BTC Lead-Lag`) | **`+41.8%`** | **`+0.44`** | **`26.6%`** | **+104.8 pp** sobre ETH |
| **`PORTAFOLIO 50/50`** | **`+39.3%`** | **`+0.45`** | **`27.5%`** | **+76.0 pp** sobre B&H 50/50 (`40 bps: SR +0.38`) |

---

## 3. Conclusión Estratégica Antes de la Capa Emocional (Fase 1B)

1. **Base de Mercado Certificada (`THERMOS-BASE v1`):** Supera ampliamente al mercado en los 5.5 años (`+39.3%` vs `-36.7%` de B&H 50/50), reduce el MaxDD de `~79%` a `27.5%`, sobrevive el Crash de 2022 (`+33.5%`, `DD 16.9%`) y resiste duplicar comisiones (`40 bps`).
2. **Brecha Exacta que Debe Resolver la Capa Emocional (`Fase 1B`):** La base algorítmica pura todavía no alcanza los criterios institucionales de despliegue real (`SR >= 0.85`, `DSR >= 0.90`, `MaxDD < 20%`) porque sufre falsas rupturas en rangos laterales (especialmente 2024–2026).
3. **Misión Medible de la Capa Emocional (`GDELT 2.0 + ProsusAI/finbert + Wikimedia Atención`):** Actuar como **filtro de convicción narrativa y veto de pánico factual / euforia retail** sobre `THERMOS-BASE v1`. Solo se aprobará si demuestra en prueba de ablación *out-of-sample* (`p < 0.05`) elevar el Sharpe y reducir las falsas entradas laterales sin romper los límites de `$50 USDC`.
