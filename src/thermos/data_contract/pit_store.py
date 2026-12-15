"""Almacenamiento Parquet append-only y cruce temporal estricto Point-in-Time."""

from __future__ import annotations

import hashlib
from pathlib import Path

import polars as pl


def pit_asof_join(
    decision_bars: pl.DataFrame,
    feature_events: pl.DataFrame,
    feature_cols: list[str],
    bar_ts_col: str = "close_ts_ms",
    avail_ts_col: str = "available_ts_ms",
    by_col: str | None = "symbol",
    max_staleness_ms: int | None = None,
) -> pl.DataFrame:
    """Une eventos por `available_ts_ms <= bar_ts_col` sin permitir fuga temporal futura."""
    if bar_ts_col not in decision_bars.columns:
        raise KeyError(f"Columna {bar_ts_col!r} ausente en decision_bars")
    if avail_ts_col not in feature_events.columns:
        raise KeyError(f"Columna {avail_ts_col!r} ausente en feature_events")

    if "event_ts_ms" in feature_events.columns:
        bad = feature_events.filter(pl.col(avail_ts_col) < pl.col("event_ts_ms"))
        if bad.height > 0:
            raise ValueError("feature_events contiene filas con available_ts_ms < event_ts_ms")

    sort_keys = [by_col, bar_ts_col] if by_col else [bar_ts_col]
    tmp_avail_col = "__pit_right_available_ts_ms"
    select_cols = ([by_col] if by_col else []) + [avail_ts_col, *feature_cols]
    right = (
        feature_events.select(select_cols)
        .rename({avail_ts_col: tmp_avail_col})
        .sort([by_col, tmp_avail_col] if by_col else [tmp_avail_col])
    )
    left = decision_bars.sort(sort_keys)

    joined = left.join_asof(
        right,
        left_on=bar_ts_col,
        right_on=tmp_avail_col,
        by=by_col,
        strategy="backward",
        tolerance=max_staleness_ms,
        allow_exact_matches=True,
    )

    # Aserción dura anti-lookahead: jamás debe existir un registro unido del futuro
    leaked = joined.filter(
        pl.col(tmp_avail_col).is_not_null() & (pl.col(tmp_avail_col) > pl.col(bar_ts_col))
    )
    if leaked.height > 0:
        raise AssertionError(f"Fuga temporal detectada en {leaked.height} filas")
    return joined.drop(tmp_avail_col)


class PITStore:
    """Persistencia Parquet ZSTD con verificación SHA-256."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def write_parquet(self, df: pl.DataFrame, relative_path: str) -> tuple[Path, str]:
        target = self.root_dir / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(target, compression="zstd")
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        return target, digest

    def read_parquet(self, relative_path: str) -> pl.DataFrame:
        return pl.read_parquet(self.root_dir / relative_path)
