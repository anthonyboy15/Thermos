"""Etapas 2 y 3 del Radar Emocional: Google Gemini Free Tier (Cascada 2 Niveles) + fallback OpenCode Go."""

from __future__ import annotations

import json
import math
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

import httpx
import torch
from pydantic import BaseModel, Field

from thermos.nlp_sensor.event_clusterer import NewsEventCluster

GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_SCREENER_MODEL = "gemini-3.5-flash-lite"  # Free Tier: 15 RPM / 500 RPD
DEFAULT_GEMINI_ESCALATOR_MODEL = "gemini-3-flash-preview"  # Free Tier: 5 RPM / 20 RPD (rápido ~8s, equilibrio óptimo)
OPENCODE_GO_BASE_URL = "https://opencode.ai/zen/go/v1"
DEFAULT_DEEPSEEK_MODEL = "deepseek-v4.1-flash"

_SHOCK_BEAR_RE = re.compile(
    r"\b(hack|hacked|exploit|breach|quantum\s+\w*\s*(break|broken|crack|threat)|"
    r"cryptograph\w*\s+(break|broken|flaw|vulnerab\w*)|ecdsa\s+(break|broken|flaw)|"
    r"insolvency|bankrupt|emergency hike|sec sues|ofac sanction|depeg)\b",
    re.IGNORECASE,
)
_SHOCK_BULL_RE = re.compile(
    r"\b(etf approved|rate cut|quantitative easing|strategic reserve|sovereign fund buys)\b",
    re.IGNORECASE,
)


class NewsClusterAssessment(BaseModel):
    cluster_id: str
    novelty: float = Field(ge=0.0, le=1.0)
    severity: float = Field(ge=0.0, le=10.0)
    direction_btc: float = Field(ge=-1.0, le=1.0)
    direction_eth: float = Field(ge=-1.0, le=1.0)
    direction_sol: float = Field(ge=-1.0, le=1.0)
    emotion_regime: Literal[
        "STRUCTURAL_FEAR",
        "PANIC_CAPITULATION",
        "EUPHORIA_FOMO",
        "INSTITUTIONAL_BULL",
        "NOISE",
    ]
    horizon: Literal["INTRADAY", "SWING", "STRUCTURAL"]
    reasoning: str = ""
    model_used: str = ""


def classify_cluster_heuristic_dryrun(
    cluster: NewsEventCluster,
) -> NewsClusterAssessment:
    """Clasificador determinista offline (dry-run sin costo) para pruebas y fallback."""
    blob = " | ".join(cluster.sample_titles + cluster.sample_summaries)
    if _SHOCK_BEAR_RE.search(blob):
        return NewsClusterAssessment(
            cluster_id=cluster.cluster_id,
            novelty=0.90,
            severity=9.0,
            direction_btc=-0.90,
            direction_eth=-0.85,
            direction_sol=-0.85,
            emotion_regime="STRUCTURAL_FEAR",
            horizon="STRUCTURAL",
            reasoning="Shock bajista estructural (seguridad/criptografía/regulador/liquidez).",
        )
    if _SHOCK_BULL_RE.search(blob):
        return NewsClusterAssessment(
            cluster_id=cluster.cluster_id,
            novelty=0.85,
            severity=8.0,
            direction_btc=0.80,
            direction_eth=0.75,
            direction_sol=0.70,
            emotion_regime="INSTITUTIONAL_BULL",
            horizon="SWING",
            reasoning="Catalizador alcista institucional/macro confirmado.",
        )
    return NewsClusterAssessment(
        cluster_id=cluster.cluster_id,
        novelty=0.35,
        severity=2.5,
        direction_btc=0.0,
        direction_eth=0.0,
        direction_sol=0.0,
        emotion_regime="NOISE",
        horizon="INTRADAY",
        reasoning="Titular informativo sin catalizador estructural.",
    )


class DeepSeekNewsRadar:
    """Radar Emocional en Cascada (Google Gemini Free Tier primario + fallback OpenCode Go).

    Equilibrio óptimo de cuotas gratuitas (Google AI Studio):
    - Nivel 1 (Screener): `gemini-3.5-flash-lite` (500 RPD) clasifica los 40-120 clusters diarios.
    - Nivel 2 (Verificador): `gemini-3-flash-preview` (20 RPD, cap 15/día) re-evalúa solo eventos
      críticos (severidad >= 6.0, fuente Tier 1 con severidad >= 4.0, o >= 3 fuentes con sev >= 4.0).
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = OPENCODE_GO_BASE_URL,
        model: str = DEFAULT_GEMINI_SCREENER_MODEL,
        max_daily_calls: int = 120,
        timeout: float = 45.0,
        session_id: str | None = None,
        provider: str | None = None,
        escalator_model: str = DEFAULT_GEMINI_ESCALATOR_MODEL,
        max_escalator_calls: int = 15,
    ) -> None:
        gemini_key = os.environ.get("GEMINI_API_KEY", "")
        opencode_key = os.environ.get("OPENCODE_API_KEY", "")
        if api_key is not None:
            self.api_key = api_key
            self.provider = provider or ("gemini" if api_key.startswith("AQ.") or api_key.startswith("AIza") else "opencode")
        elif provider == "opencode" or (not gemini_key and opencode_key and provider != "gemini"):
            self.api_key = opencode_key
            self.provider = "opencode"
            if model == DEFAULT_GEMINI_SCREENER_MODEL:
                model = DEFAULT_DEEPSEEK_MODEL
        else:
            self.api_key = gemini_key
            self.provider = provider or "gemini"

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.escalator_model = escalator_model
        self.max_daily_calls = int(max_daily_calls)
        self.max_escalator_calls = int(max_escalator_calls)
        self.timeout = float(timeout)
        self.session_id = session_id or f"thermos-radar-{uuid.uuid4().hex[:12]}"
        self.calls_today = 0
        self.escalator_calls_today = 0
        self._utc_day = datetime.now(timezone.utc).date()

    def _reset_if_new_utc_day(self) -> None:
        today = datetime.now(timezone.utc).date()
        if today != self._utc_day:
            self._utc_day = today
            self.calls_today = 0
            self.escalator_calls_today = 0

    def _build_prompt(self, cluster: NewsEventCluster, polymarket_context: list[dict[str, Any]] | None) -> str:
        poly_txt = json.dumps(polymarket_context[:5], ensure_ascii=False) if polymarket_context else "[]"
        return (
            "Eres un analista cuantitativo institucional de cripto y macro.\n"
            "Evalúa este evento agrupado y responde SOLO en JSON válido con las claves exactas:\n"
            '{"novelty": float[0..1], "severity": float[0..10], '
            '"direction_btc": float[-1..1], "direction_eth": float[-1..1], "direction_sol": float[-1..1], '
            '"emotion_regime": "STRUCTURAL_FEAR"|"PANIC_CAPITULATION"|"EUPHORIA_FOMO"|"INSTITUTIONAL_BULL"|"NOISE", '
            '"horizon": "INTRADAY"|"SWING"|"STRUCTURAL", "reasoning": str (máx 25 palabras)}\n\n'
            f"Tier más alto: {cluster.tier_min} | Fuentes ({cluster.source_count}): {', '.join(cluster.sources[:6])}\n"
            f"Titulares: {json.dumps(cluster.sample_titles, ensure_ascii=False)}\n"
            f"Resúmenes: {json.dumps(cluster.sample_summaries, ensure_ascii=False)}\n"
            f"Polymarket (probabilidades dinero real): {poly_txt}"
        )

    def _call_llm_json(self, model_name: str, prompt: str) -> dict[str, Any]:
        if self.provider == "gemini":
            url = f"{GEMINI_API_BASE_URL}/models/{model_name}:generateContent"
            payload = {
                "systemInstruction": {"parts": [{"text": "Responde únicamente JSON válido sin markdown."}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.1,
                    "responseMimeType": "application/json",
                },
            }
            r = httpx.post(url, params={"key": self.api_key}, json=payload, timeout=self.timeout)
            r.raise_for_status()
            data = r.json()
            raw_content = str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()
        else:
            payload = {
                "model": model_name,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "Responde únicamente JSON válido sin markdown."},
                    {"role": "user", "content": prompt},
                ],
            }
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "x-opencode-session": self.session_id,
            }
            r = httpx.post(f"{self.base_url}/chat/completions", json=payload, headers=headers, timeout=self.timeout)
            r.raise_for_status()
            raw_content = str(r.json()["choices"][0]["message"]["content"]).strip()

        if raw_content.startswith("```"):
            raw_content = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_content, flags=re.DOTALL).strip()
        return json.loads(raw_content)

    def _should_escalate(self, cluster: NewsEventCluster, tier1: NewsClusterAssessment) -> bool:
        if self.provider != "gemini" or not self.escalator_model:
            return False
        if self.escalator_calls_today >= self.max_escalator_calls:
            return False
        if tier1.severity >= 6.0:
            return True
        if (cluster.tier_min == 1 or cluster.source_count >= 3) and tier1.severity >= 4.0:
            return True
        return False

    def classify_cluster(
        self,
        cluster: NewsEventCluster,
        polymarket_context: list[dict[str, Any]] | None = None,
        dry_run: bool = False,
    ) -> NewsClusterAssessment:
        self._reset_if_new_utc_day()
        if dry_run or not self.api_key or self.calls_today >= self.max_daily_calls:
            res = classify_cluster_heuristic_dryrun(cluster)
            res.model_used = "heuristic_dryrun"
            return res

        prompt = self._build_prompt(cluster, polymarket_context)
        parsed = self._call_llm_json(self.model, prompt)
        self.calls_today += 1
        tier1 = NewsClusterAssessment(cluster_id=cluster.cluster_id, model_used=self.model, **parsed)

        if self._should_escalate(cluster, tier1):
            try:
                esc_prompt = (
                    f"{prompt}\n\n[Evaluación preliminar Nivel 1 ({self.model}): "
                    f"sev={tier1.severity}, regime={tier1.emotion_regime}. Confirma o corrige con rigor institucional.]"
                )
                parsed_esc = self._call_llm_json(self.escalator_model, esc_prompt)
                self.escalator_calls_today += 1
                return NewsClusterAssessment(cluster_id=cluster.cluster_id, model_used=self.escalator_model, **parsed_esc)
            except Exception:
                return tier1

        return tier1


GeminiNewsRadar = DeepSeekNewsRadar


def apply_news_shock_and_emotion_modulation(
    w_target: torch.Tensor,
    assessments: list[tuple[NewsEventCluster, NewsClusterAssessment]],
    now_ts_ms: int,
    half_life_hours: float = 12.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Etapa 3: Escudo inmediato de Shock (confirmado >=2 fuentes o Tier 1) + modulador 12h."""
    w_out = w_target.clone()
    shock_triggered = False
    shock_reasons: list[str] = []
    agg_dir = torch.zeros(3, dtype=w_out.dtype, device=w_out.device)
    euphoria_score = 0.0
    panic_score = 0.0

    for cluster, res in assessments:
        age_h = max(0.0, (now_ts_ms - cluster.latest_ts_ms) / 3_600_000.0)
        decay = math.exp(-math.log(2.0) * age_h / max(half_life_hours, 1e-3))
        confirmed = (cluster.source_count >= 2) or (cluster.tier_min == 1)

        # 1. Escudo de Shock inmediato (ej. vulnerabilidad criptográfica / hack / Fed sorpresa)
        if confirmed and res.severity >= 8.0 and res.novelty >= 0.70 and age_h <= 4.0:
            dirs = torch.tensor([res.direction_btc, res.direction_eth, res.direction_sol], dtype=w_out.dtype, device=w_out.device)
            for idx in range(min(3, w_out.shape[-1])):
                if float(dirs[idx].item()) <= -0.60 and float(w_out[0, idx].item()) > 0.0:
                    w_out[:, idx] = 0.0
                    shock_triggered = True
                elif float(dirs[idx].item()) >= 0.60 and float(w_out[0, idx].item()) < 0.0:
                    w_out[:, idx] = 0.0
                    shock_triggered = True
            shock_reasons.append(f"{cluster.canonical_title[:80]} (sev={res.severity})")

        # 2. Acumulación emocional continua (severidad >= 4)
        if res.severity >= 4.0 and res.emotion_regime != "NOISE":
            w_ev = decay * (res.severity / 10.0) * res.novelty
            agg_dir += w_ev * torch.tensor([res.direction_btc, res.direction_eth, res.direction_sol], dtype=w_out.dtype, device=w_out.device)
            if res.emotion_regime == "EUPHORIA_FOMO":
                euphoria_score += w_ev
            elif res.emotion_regime in ("PANIC_CAPITULATION", "STRUCTURAL_FEAR"):
                panic_score += w_ev

    # Modulación suave (nunca invierte el sistema por sí sola; solo recorta riesgo en extremos)
    if euphoria_score >= 0.6:
        w_out = torch.where(w_out > 0.0, w_out * 0.65, w_out)
    if panic_score >= 0.8:
        w_out = torch.where(w_out < 0.0, w_out * 0.50, w_out)

    meta = {
        "shock_triggered": shock_triggered,
        "shock_reasons": shock_reasons,
        "euphoria_score": round(euphoria_score, 3),
        "panic_score": round(panic_score, 3),
        "net_emotion_bias": [round(float(x), 3) for x in agg_dir.tolist()],
    }
    return w_out, meta
