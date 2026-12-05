"""Latching kill switch: ACTIVE -> HALTED -> RECOVERY -> ACTIVE."""

from __future__ import annotations

from enum import StrEnum


class KillState(StrEnum):
    ACTIVE = "ACTIVE"
    HALTED = "HALTED"
    RECOVERY = "RECOVERY"


class KillSwitch:
    def __init__(self) -> None:
        self.state = KillState.ACTIVE
        self.reason = ""

    @property
    def allows_orders(self) -> bool:
        return self.state is KillState.ACTIVE

    def trip(self, reason: str) -> bool:
        if self.state is KillState.HALTED:
            return False
        self.state, self.reason = KillState.HALTED, reason
        return True

    def reset(self, operator: str) -> None:
        """An explicit, attributed action; nothing resets the switch automatically."""
        if self.state is not KillState.HALTED or not operator:
            raise ValueError("reset requires a halted switch and a named operator")
        self.state = KillState.RECOVERY

    def health_check(self, data_fresh: bool, within_limits: bool) -> None:
        if self.state is KillState.RECOVERY and data_fresh and within_limits:
            self.state, self.reason = KillState.ACTIVE, ""
