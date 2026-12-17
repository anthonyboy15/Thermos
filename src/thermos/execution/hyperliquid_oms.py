"""OMS minimalista y determinista sobre hyperliquid-python-sdk (sin scheduleCancel)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from hyperliquid.utils.signing import Grouping, OrderRequest


@dataclass(frozen=True)
class OMSConfig:
    use_schedule_cancel: bool = False  # Ajuste 2: DEBE ser siempre False
    margin_mode: str = "isolated"
    max_leverage_int: int = 2
    entry_alo_timeout_sec: int = 45
    max_ioc_chase_bps: float = 15.0
    sl_ack_timeout_ms: int = 1500
    slippage_guard_bps: float = 80.0

    def __post_init__(self) -> None:
        if self.use_schedule_cancel:
            raise RuntimeError(
                "scheduleCancel está PROHIBIDO en THERMOS (Ajuste 2): "
                "cancela órdenes trigger normalTpsl en L1 dejando posiciones sin Stop-Loss."
            )
        if self.margin_mode != "isolated":
            raise ValueError("THERMOS exige margen aislado ('isolated') por seguridad de $50 USDC.")


def round_price_sigfigs(price: float, sigfigs: int = 5) -> float:
    """Redondea precios a 5 cifras significativas (regla de tick de Hyperliquid)."""
    if price <= 0:
        raise ValueError(f"Precio inválido: {price}")
    return float(f"{price:.{sigfigs}g}")


class HyperliquidOMS:
    """Construye y reconcilia órdenes L1 nativas preservando triggers Stop-Loss."""

    def __init__(self, cfg: OMSConfig | None = None, exchange_client: Any = None) -> None:
        self.cfg = cfg or OMSConfig()
        self.exchange = exchange_client

    def schedule_cancel(self, *_args: Any, **_kwargs: Any) -> None:
        """Bloqueo explícito en código contra uso accidental de scheduleCancel."""
        raise RuntimeError(
            "scheduleCancel está PROHIBIDO en THERMOS (Ajuste 2): "
            "cancela órdenes trigger normalTpsl en L1 dejando la posición descubierta."
        )

    def build_entry_and_sl_orders(
        self,
        coin: str,
        is_buy: bool,
        size: float,
        limit_px: float,
        stop_loss_px: float,
        take_profit_px: float | None = None,
        tif: str = "Ioc",
    ) -> tuple[list[OrderRequest], Grouping]:
        """Construye orden agrupada `normalTpsl` con entrada (IOC/ALO) y SL L1 persistente."""
        if tif not in ("Ioc", "Alo"):
            raise ValueError(f"TIF de entrada no permitido: {tif!r}. Solo 'Ioc' o 'Alo' con timeout corto.")

        entry_px = round_price_sigfigs(limit_px)
        sl_trig = round_price_sigfigs(stop_loss_px)
        # Precio límite de respaldo amplio para SL trigger isMarket=True (tolerancia Hyperliquid)
        sl_limit_px = round_price_sigfigs(sl_trig * (0.95 if is_buy else 1.05))

        orders: list[OrderRequest] = [
            {
                "coin": coin,
                "is_buy": is_buy,
                "sz": size,
                "limit_px": entry_px,
                "order_type": {"limit": {"tif": tif}},  # type: ignore[typeddict-item]
                "reduce_only": False,
            },
            {
                "coin": coin,
                "is_buy": not is_buy,
                "sz": size,
                "limit_px": sl_limit_px,
                "order_type": {"trigger": {"triggerPx": sl_trig, "isMarket": True, "tpsl": "sl"}},
                "reduce_only": True,
            },
        ]

        if take_profit_px is not None:
            tp_px = round_price_sigfigs(take_profit_px)
            orders.append(
                {
                    "coin": coin,
                    "is_buy": not is_buy,
                    "sz": size,
                    "limit_px": tp_px,
                    "order_type": {"limit": {"tif": "Alo"}},
                    "reduce_only": True,
                }
            )

        return orders, "normalTpsl"

    @staticmethod
    def filter_orphan_entries_to_cancel(open_orders: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Al reconectar, selecciona SOLO órdenes de entrada (`reduceOnly=False`, no trigger).

        Garantiza que los Stop-Loss `normalTpsl` (`reduceOnly=True` / `isTrigger=True`)
        alojados en L1 permanezcan 100% intactos.
        """
        to_cancel: list[dict[str, Any]] = []
        for order in open_orders:
            is_reduce_only = bool(order.get("reduceOnly", False))
            is_trigger = bool(order.get("isTrigger", False)) or ("trigger" in str(order.get("orderType", "")).lower())
            if not is_reduce_only and not is_trigger:
                to_cancel.append({"coin": order["coin"], "oid": int(order["oid"])})
        return to_cancel

    def ensure_isolated_margin(self, coin: str) -> Any:
        if self.exchange is None:
            return {"status": "dry_run", "coin": coin, "is_cross": False}
        return self.exchange.update_leverage(self.cfg.max_leverage_int, coin, is_cross=False)

    def submit_entry_with_sl(
        self,
        coin: str,
        is_buy: bool,
        size: float,
        limit_px: float,
        stop_loss_px: float,
        take_profit_px: float | None = None,
        tif: str = "Ioc",
    ) -> dict[str, Any]:
        """Envía orden agrupada en Hyperliquid y audita la latencia del ACK de Stop-Loss."""
        if self.exchange is None:
            raise RuntimeError("exchange_client es requerido para envío real")

        orders, grouping = self.build_entry_and_sl_orders(
            coin=coin,
            is_buy=is_buy,
            size=size,
            limit_px=limit_px,
            stop_loss_px=stop_loss_px,
            take_profit_px=take_profit_px,
            tif=tif,
        )
        t0 = time.perf_counter()
        resp = self.exchange.bulk_orders(orders, grouping=grouping)
        ack_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "response": resp,
            "ack_ms": ack_ms,
            "sl_ack_ok": ack_ms <= self.cfg.sl_ack_timeout_ms,
        }

    def build_maker_first_rebalance_plan(
        self,
        coin: str,
        is_buy: bool,
        size: float,
        best_bid: float,
        best_ask: float,
        stop_loss_px: float,
        take_profit_px: float | None = None,
    ) -> dict[str, Any]:
        """Genera plan Maker-First (`Alo` Post-Only en BBO) con fallback `Ioc` acotado.

        Preserva la regla inviolable Ajuste 2: jamás usa `scheduleCancel`; si el `Alo`
        expira tras `entry_alo_timeout_sec`, solo se cancela la entrada (`reduceOnly=False`)
        manteniendo intacto cualquier `normalTpsl` L1 existente.
        """
        if best_bid <= 0 or best_ask <= 0 or best_ask < best_bid:
            raise ValueError(f"BBO inválido para {coin}: bid={best_bid}, ask={best_ask}")
        mid = 0.5 * (best_bid + best_ask)
        maker_px = round_price_sigfigs(best_bid if is_buy else best_ask)
        chase_mult = self.cfg.max_ioc_chase_bps / 10_000.0
        ioc_cap_px = round_price_sigfigs(mid * (1.0 + chase_mult) if is_buy else mid * (1.0 - chase_mult))

        alo_orders, grouping = self.build_entry_and_sl_orders(
            coin=coin,
            is_buy=is_buy,
            size=size,
            limit_px=maker_px,
            stop_loss_px=stop_loss_px,
            take_profit_px=take_profit_px,
            tif="Alo",
        )
        return {
            "coin": coin,
            "grouping": grouping,
            "primary_orders": alo_orders,
            "alo_timeout_sec": self.cfg.entry_alo_timeout_sec,
            "fallback_tif": "Ioc",
            "fallback_limit_px": ioc_cap_px,
            "use_schedule_cancel": False,
        }

    @staticmethod
    def compute_trailing_sl_update(
        is_buy: bool,
        entry_px: float,
        current_px: float,
        current_sl_px: float,
        atr_px: float,
        trigger_atr_mult: float = 2.5,
        trail_atr_mult: float = 1.5,
    ) -> float | None:
        """Calcula nuevo Stop-Loss L1 (normalTpsl) si ganancia >= 2.5x ATR; nunca ensancha el SL."""
        if atr_px <= 0 or entry_px <= 0 or current_px <= 0:
            return None
        if is_buy:
            if (current_px - entry_px) < trigger_atr_mult * atr_px:
                return None
            cand = round_price_sigfigs(max(entry_px, current_px - trail_atr_mult * atr_px))
            return cand if cand > current_sl_px else None
        if (entry_px - current_px) < trigger_atr_mult * atr_px:
            return None
        cand = round_price_sigfigs(min(entry_px, current_px + trail_atr_mult * atr_px))
        return cand if cand < current_sl_px else None

    @staticmethod
    def should_trigger_funding_bleed_exit(
        recent_funding_4h_rates: list[float],
        is_long: bool,
        max_apr_bleed: float = 0.50,
        consecutive_bars: int = 3,
    ) -> bool:
        """Activa salida protectora si el funding pagado supera >50% APR por 3 barras 4h seguidas."""
        if len(recent_funding_4h_rates) < consecutive_bars:
            return False
        bar_thr = max_apr_bleed / 2190.0
        tail = recent_funding_4h_rates[-consecutive_bars:]
        if is_long:
            return all(r > bar_thr for r in tail)
        return all((-r) > bar_thr for r in tail)
