"""Outdoor Night LED controller abstraction (Pi GPIO 17 + Mac simulator)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
import logging

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LEDTransition:
    """Logged LED ON/OFF state change."""

    timestamp_s: float
    is_on: bool
    reason: str


def _is_night_hour(night_start_hour: int, night_end_hour: int, hour: int | None = None) -> bool:
    h = datetime.now().hour if hour is None else int(hour) % 24
    if night_start_hour == night_end_hour:
        return True
    if night_start_hour < night_end_hour:
        return night_start_hour <= h < night_end_hour
    return h >= night_start_hour or h < night_end_hour


class BaseLEDController(ABC):
    """Abstract Night LED controller with actor-triggered hold timer."""

    def __init__(
        self,
        hold_sec: float = 45.0,
        night_start_hour: int = 18,
        night_end_hour: int = 6,
        override_mode: str = "auto",
    ) -> None:
        self.hold_sec = float(hold_sec)
        self.night_start_hour = int(night_start_hour)
        self.night_end_hour = int(night_end_hour)
        self.override_mode = override_mode
        self._is_on: bool = False
        self._hold_until_s: float = -float("inf")
        self.transitions: list[LEDTransition] = []

    @property
    def is_on(self) -> bool:
        return self._is_on

    def set_override(self, mode: str) -> None:
        norm = mode.strip().lower()
        if norm not in ("auto", "force_on", "force_off"):
            raise ValueError(f"Invalid LED override mode: {mode!r}")
        self.override_mode = norm

    @abstractmethod
    def _apply_hardware(self, state: bool) -> None:
        """Apply physical or simulated LED state."""

    def update(
        self,
        has_actor: bool,
        timestamp_s: float,
        is_night_override: bool | None = None,
    ) -> bool:
        """Update LED state; returns ``True`` iff an ON/OFF transition occurred."""
        ts = float(timestamp_s)
        is_night = (
            bool(is_night_override)
            if is_night_override is not None
            else _is_night_hour(self.night_start_hour, self.night_end_hour)
        )

        desired = False
        reason = "idle"
        if self.override_mode == "force_on":
            desired = True
            reason = "manual_force_on"
        elif self.override_mode == "force_off":
            desired = False
            reason = "manual_force_off"
        elif is_night:
            if has_actor:
                self._hold_until_s = ts + self.hold_sec
                desired = True
                reason = "actor_detected"
            elif ts < self._hold_until_s:
                desired = True
                reason = "hold_timer"
            else:
                desired = False
                reason = "hold_expired"

        if desired != self._is_on:
            self._is_on = desired
            self._apply_hardware(desired)
            self.transitions.append(LEDTransition(timestamp_s=ts, is_on=desired, reason=reason))
            return True
        return False

    def simulate_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Pass-through on real hardware; overridden in MockLEDController."""
        return frame_bgr


class PiGPIOLEDController(BaseLEDController):
    """Raspberry Pi 5 GPIO LED relay controller (lazy-imports gpiozero)."""

    def __init__(
        self,
        pin: int = 17,
        hold_sec: float = 45.0,
        night_start_hour: int = 18,
        night_end_hour: int = 6,
        override_mode: str = "auto",
    ) -> None:
        super().__init__(
            hold_sec=hold_sec,
            night_start_hour=night_start_hour,
            night_end_hour=night_end_hour,
            override_mode=override_mode,
        )
        self.pin = int(pin)
        from gpiozero import OutputDevice  # type: ignore[import-not-found]

        self._device = OutputDevice(self.pin, active_high=True, initial_value=False)

    def _apply_hardware(self, state: bool) -> None:
        if state:
            self._device.on()
        else:
            self._device.off()


class MockLEDController(BaseLEDController):
    """Mac / CI Night LED simulator with optional synthetic frame brightening."""

    def __init__(
        self,
        hold_sec: float = 45.0,
        night_start_hour: int = 18,
        night_end_hour: int = 6,
        override_mode: str = "auto",
        simulate_brighten_gain: float = 1.6,
        dark_dim_factor: float = 0.45,
        apply_visual_sim: bool = False,
    ) -> None:
        super().__init__(
            hold_sec=hold_sec,
            night_start_hour=night_start_hour,
            night_end_hour=night_end_hour,
            override_mode=override_mode,
        )
        self.simulate_brighten_gain = float(simulate_brighten_gain)
        self.dark_dim_factor = float(dark_dim_factor)
        self.apply_visual_sim = bool(apply_visual_sim)

    def _apply_hardware(self, state: bool) -> None:
        logger.info("MockLED GPIO17 -> %s", "ON" if state else "OFF")

    def simulate_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        if not self.apply_visual_sim:
            return frame_bgr
        factor = self.dark_dim_factor * (self.simulate_brighten_gain if self._is_on else 1.0)
        return np.clip(frame_bgr.astype(np.float32) * factor, 0, 255).astype(np.uint8)
