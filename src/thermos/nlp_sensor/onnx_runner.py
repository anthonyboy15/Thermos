"""Runner determinista en CPU (onnxruntime) para `ProsusAI/finbert` congelado pre-2020."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


@dataclass(frozen=True)
class SentimentOutput:
    p_positive: float
    p_negative: float
    p_neutral: float
    net_polarity: float  # p_positive - p_negative en [-1, +1]
    latency_ms: float
    timed_out: bool = False


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class FrozenONNXSentimentSensor:
    """Aisla la inferencia de texto del ejecutor de órdenes; fallback seguro a 0.0."""

    def __init__(
        self,
        onnx_path: str | Path,
        tokenizer_path: str | Path,
        expected_sha256: str | None = None,
        max_tokens: int = 128,
        timeout_ms: int = 2000,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.max_tokens = max_tokens
        self.timeout_ms = timeout_ms

        if expected_sha256 is not None:
            actual = hashlib.sha256(self.onnx_path.read_bytes()).hexdigest()
            if actual != expected_sha256:
                raise ValueError(
                    f"SHA-256 mismatch en modelo ONNX: esperado {expected_sha256}, actual {actual}"
                )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = True
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self.tokenizer.enable_truncation(max_length=self.max_tokens)
        self.tokenizer.enable_padding(length=self.max_tokens)

    def score_batch(
        self,
        sanitized_texts: list[str],
        preprocess_fn: Callable[[str], str] | None = None,
    ) -> list[SentimentOutput]:
        """Ejecuta inferencia determinista en CPU; ante timeout/error devuelve neutro (0.0)."""
        if not sanitized_texts:
            return []
        t0 = time.perf_counter()
        try:
            texts = [preprocess_fn(t) if preprocess_fn else t for t in sanitized_texts]
            encodings = self.tokenizer.encode_batch(texts)
            input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

            feed: dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)

            logits = self.session.run(None, feed)[0]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if elapsed_ms > self.timeout_ms:
                return [
                    SentimentOutput(0.0, 0.0, 1.0, 0.0, elapsed_ms, timed_out=True)
                    for _ in sanitized_texts
                ]

            probs = _softmax(np.asarray(logits, dtype=np.float64))
            # Orden oficial verificado de ProsusAI/finbert: {0: positive, 1: negative, 2: neutral}
            outputs: list[SentimentOutput] = []
            for row in probs:
                p_pos, p_neg, p_neu = float(row[0]), float(row[1]), float(row[2])
                outputs.append(
                    SentimentOutput(
                        p_positive=p_pos,
                        p_negative=p_neg,
                        p_neutral=p_neu,
                        net_polarity=p_pos - p_neg,
                        latency_ms=elapsed_ms / len(sanitized_texts),
                        timed_out=False,
                    )
                )
            return outputs
        except Exception:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return [
                SentimentOutput(0.0, 0.0, 1.0, 0.0, elapsed_ms, timed_out=True)
                for _ in sanitized_texts
            ]
