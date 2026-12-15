"""Kill-switches deterministas de cuenta (-3% día, -6% semana, -25% equity) y timeout SL."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RiskAccountState:
    peak_equity_usd: float = 50.0
    day_start_equity_usd: float = 50.0
    week_start_equity_usd: float = 50.0
    current_equity_usd: float = 50.0
    halted_permanently: bool = False
    cooldown_reason: str | None = None


class CircuitBreakerMonitor:
    """Evalúa límites hard-coded de pérdida y latencia crítica de Stop-Loss."""

    def __init__(
        self,
        max_daily_loss_pct: float = 0.030,
        max_weekly_loss_pct: float = 0.060,
        account_kill_switch_dd_pct: float = 0.250,
        sl_ack_timeout_ms: int = 1500,
    ) -> None:
        self.max_daily_loss_pct = max_daily_loss_pct
        self.max_weekly_loss_pct = max_weekly_loss_pct
        self.account_kill_switch_dd_pct = account_kill_switch_dd_pct
        self.sl_ack_timeout_ms = sl_ack_timeout_ms

    def check_account(self, state: RiskAccountState) -> tuple[bool, str]:
        if state.halted_permanently:
            return False, "PERMANENT_ACCOUNT_HALT"

        if state.peak_equity_usd > 0:
            dd = (state.peak_equity_usd - state.current_equity_usd) / state.peak_equity_usd
            if dd >= self.account_kill_switch_dd_pct:
                state.halted_permanently = True
                state.cooldown_reason = "ACCOUNT_KILL_SWITCH_25PCT"
                return False, "ACCOUNT_KILL_SWITCH_25PCT"

        if state.week_start_equity_usd > 0:
            wk_loss = (state.week_start_equity_usd - state.current_equity_usd) / state.week_start_equity_usd
            if wk_loss >= self.max_weekly_loss_pct:
                state.cooldown_reason = "WEEKLY_LOSS_LIMIT_6PCT"
                return False, "WEEKLY_LOSS_LIMIT_6PCT"

        if state.day_start_equity_usd > 0:
            day_loss = (state.day_start_equity_usd - state.current_equity_usd) / state.day_start_equity_usd
            if day_loss >= self.max_daily_loss_pct:
                state.cooldown_reason = "DAILY_LOSS_LIMIT_3PCT"
                return False, "DAILY_LOSS_LIMIT_3PCT"

        return True, "OK"

    def evaluate_sl_ack_latency(self, ack_ms: float) -> str:
        """Si el Stop-Loss en L1 tarda > 1,500 ms en confirmarse, exige EMERGENCY_FLATTEN."""
        if ack_ms > self.sl_ack_timeout_ms:
            return "EMERGENCY_FLATTEN"
        return "SL_CONFIRMED"
