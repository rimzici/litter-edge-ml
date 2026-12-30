"""Hot-reloading runtime configuration store for edge_runtime."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
from typing import Any


@dataclass
class LEDConfig:
    """Outdoor Night LED controller configuration."""

    enabled: bool = True
    gpio_pin: int = 17
    hold_sec: float = 45.0
    override_mode: str = "auto"  # "auto" | "force_on" | "force_off"
    night_start_hour: int = 18
    night_end_hour: int = 6
    simulate_night: bool = False
    simulate_brighten_gain: float = 1.6


@dataclass
class Stage3Config:
    """Async Stage-3 VLM crop-verification configuration."""

    enabled: bool = True
    backend: str = "mock"  # "mock" | "local_vlm" | "cloud_vlm"
    layout: str = "dual_crop"  # "dual_crop" | "zoom_panel"
    crop_size: int = 336
    endpoint: str = "http://127.0.0.1:11434/api/chat"
    model: str = "qwen2.5vl:3b"
    api_key_env: str = "GEMINI_API_KEY"
    timeout_sec: float = 15.0
    only_for_flagged: bool = False


@dataclass
class RuntimeConfig:
    """Top-level hot-reloadable configuration shared by daemon and Web UI."""

    profile: str = "rfdetr_small_512"
    use_onnx: bool = False
    device: str = "mps"
    conf: float = 0.35
    litter_conf: float = 0.35
    actor_classes: str = "all"
    zoom_cascade: bool = True
    enable_static_diff: bool = True
    warmup_sec: float = 3.0
    tier1_sec: float = 1.5
    tier2_sec: float = 5.0
    vehicle_wake_sec: float = 5.0
    roi_polygon: list[list[float]] = field(default_factory=list)
    led: LEDConfig = field(default_factory=LEDConfig)
    stage3: Stage3Config = field(default_factory=Stage3Config)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RuntimeConfig":
        led_raw = data.get("led") if isinstance(data.get("led"), dict) else {}
        s3_raw = data.get("stage3") if isinstance(data.get("stage3"), dict) else {}
        led_fields = {k: v for k, v in led_raw.items() if k in LEDConfig.__dataclass_fields__}
        s3_fields = {k: v for k, v in s3_raw.items() if k in Stage3Config.__dataclass_fields__}
        top_fields = {
            k: v
            for k, v in data.items()
            if k in cls.__dataclass_fields__ and k not in ("led", "stage3")
        }
        return cls(
            **top_fields,
            led=LEDConfig(**led_fields),
            stage3=Stage3Config(**s3_fields),
        )


class ConfigStore:
    """Thread-safe atomic JSON config store with mtime-based hot reload."""

    def __init__(self, path: str | Path, default_config: RuntimeConfig | None = None) -> None:
        self.path = Path(path)
        self._config: RuntimeConfig = default_config or RuntimeConfig()
        self._last_mtime: float = -1.0
        if self.path.is_file():
            self.reload_if_changed(force=True)
        else:
            self.save(self._config)

    @property
    def config(self) -> RuntimeConfig:
        return self._config

    def save(self, cfg: RuntimeConfig | dict[str, Any]) -> RuntimeConfig:
        """Atomically persist configuration JSON to disk and update cached copy."""
        new_cfg = cfg if isinstance(cfg, RuntimeConfig) else RuntimeConfig.from_dict(cfg)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(new_cfg.to_dict(), indent=2), encoding="utf-8")
        os.replace(tmp_path, self.path)
        self._config = new_cfg
        self._last_mtime = self.path.stat().st_mtime
        return new_cfg

    def update(self, patch: dict[str, Any]) -> RuntimeConfig:
        """Deep-merge a partial dict update onto the active config and persist atomically."""
        merged = self._config.to_dict()
        for k, v in patch.items():
            if k in ("led", "stage3") and isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k] = {**merged[k], **v}
            else:
                merged[k] = v
        return self.save(merged)

    def reload_if_changed(self, force: bool = False) -> bool:
        """Reload JSON from disk iff mtime advanced (or ``force=True``). Returns True if reloaded."""
        if not self.path.is_file():
            return False
        mtime = self.path.stat().st_mtime
        if not force and mtime <= self._last_mtime:
            return False
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            self._config = RuntimeConfig.from_dict(raw)
            self._last_mtime = mtime
            return True
        return False
