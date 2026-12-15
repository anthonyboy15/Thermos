"""Simulador Shadow-Paper sobre el libro en vivo para Fase 2 (4-6 semanas, >=15-20 trades)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ShadowPosition:
    symbol: str
    direction: int  # +1 Long, -1 Short
    size_contracts: float
    entry_price: float
    stop_loss_price: float
    take_profit_price: float
    entry_ts_ms: int
    max_hold_ts_ms: int
    fees_paid_usd: float = 0.0
    funding_paid_usd: float = 0.0


@dataclass
class ShadowPaperEngine:
    equity_usd: float = 50.0
    taker_fee_bps: float = 4.5
    maker_fee_bps: float = 1.5
    positions: dict[str, ShadowPosition] = field(default_factory=dict)
    closed_trades: list[dict] = field(default_factory=list)

    def open_position(
        self,
        symbol: str,
        direction: int,
        size_contracts: float,
        fill_price: float,
        stop_loss_pct: float,
        take_profit_pct: float,
        ts_ms: int,
        holding_max_hours: int,
        is_maker: bool = False,
    ) -> ShadowPosition:
        if symbol in self.positions:
            raise ValueError(f"Ya existe posición abierta en {symbol}")
        fee_rate = (self.maker_fee_bps if is_maker else self.taker_fee_bps) / 10_000.0
        notional = size_contracts * fill_price
        fee = notional * fee_rate
        self.equity_usd -= fee

        sl_px = fill_price * (1.0 - stop_loss_pct) if direction == 1 else fill_price * (1.0 + stop_loss_pct)
        tp_px = fill_price * (1.0 + take_profit_pct) if direction == 1 else fill_price * (1.0 - take_profit_pct)

        pos = ShadowPosition(
            symbol=symbol,
            direction=direction,
            size_contracts=size_contracts,
            entry_price=fill_price,
            stop_loss_price=sl_px,
            take_profit_price=tp_px,
            entry_ts_ms=ts_ms,
            max_hold_ts_ms=ts_ms + holding_max_hours * 3_600_000,
            fees_paid_usd=fee,
        )
        self.positions[symbol] = pos
        return pos

    def apply_hourly_funding(self, symbol: str, mark_price: float, hourly_rate: float) -> float:
        pos = self.positions.get(symbol)
        if pos is None:
            return 0.0
        # Long paga cuando rate > 0; Short recibe cuando rate > 0
        cashflow = -pos.direction * (pos.size_contracts * mark_price) * hourly_rate
        self.equity_usd += cashflow
        pos.funding_paid_usd += cashflow
        return cashflow

    def close_position(self, symbol: str, exit_price: float, ts_ms: int, reason: str, is_maker: bool = False) -> dict:
        pos = self.positions.pop(symbol)
        fee_rate = (self.maker_fee_bps if is_maker else self.taker_fee_bps) / 10_000.0
        exit_fee = (pos.size_contracts * exit_price) * fee_rate
        gross_pnl = pos.direction * pos.size_contracts * (exit_price - pos.entry_price)
        self.equity_usd += gross_pnl - exit_fee
        trade = {
            "symbol": symbol,
            "direction": pos.direction,
            "entry_ts_ms": pos.entry_ts_ms,
            "exit_ts_ms": ts_ms,
            "entry_price": pos.entry_price,
            "exit_price": exit_price,
            "gross_pnl_usd": gross_pnl,
            "net_pnl_usd": gross_pnl - pos.fees_paid_usd - exit_fee + pos.funding_paid_usd,
            "reason": reason,
        }
        self.closed_trades.append(trade)
        return trade
