"""play_human helper functions — sidecar serialization."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

# Allow importing from scripts/
_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from play_human import (  # noqa: E402  (path manipulation above)
    auto_center_steering,
    write_session_sidecar,
)

from src.env.types import VehicleParams  # noqa: E402
from src.training.config import HumanControl  # noqa: E402


def test_write_session_sidecar_roundtrip(tmp_path: Path) -> None:
    hc = HumanControl(steer_scale=0.3, auto_center_steering=False)
    vp = VehicleParams(max_steer_rate=0.7)
    p = write_session_sidecar(
        tmp_path,
        scenario_name="overtaking",
        human_control=hc,
        vehicle_params=vp,
        seed=123,
        timestamp="20260508_120000",
    )
    assert p.exists()
    loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
    assert loaded["scenario_name"] == "overtaking"
    assert loaded["human_control"]["steer_scale"] == 0.3
    assert loaded["human_control"]["auto_center_steering"] is False
    assert loaded["vehicle_params"]["max_steer_rate"] == 0.7
    assert loaded["seed"] == 123
    assert p.name == "session_20260508_120000.yaml"


def test_auto_center_pulls_delta_back_to_zero() -> None:
    action = np.array([0.0, 0.5, 0.0], dtype=np.float32)
    auto_center_steering(action, current_delta=0.3, max_delta=0.6)
    assert action[0] < 0.0  # δ > 0 → negative correction


def test_auto_center_does_not_override_active_steer_command() -> None:
    action = np.array([0.5, 0.5, 0.0], dtype=np.float32)
    auto_center_steering(action, current_delta=0.3, max_delta=0.6)
    assert action[0] == 0.5  # untouched
