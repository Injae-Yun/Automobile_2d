"""WMTrajectory + WMReplay + SequenceSampler unit tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.agent.world_model import SequenceSampler, WMReplay, WMTrajectory


def _make_traj(n_steps: int, scenario: str = "lane_follow") -> WMTrajectory:
    rng = np.random.default_rng(0)
    return WMTrajectory(
        obs_raycast=rng.random((n_steps, 28), dtype=np.float32),
        obs_ego=rng.standard_normal((n_steps, 5)).astype(np.float32),
        obs_goal=rng.standard_normal((n_steps, 3)).astype(np.float32),
        obs_lane_sense=rng.standard_normal((n_steps, 5)).astype(np.float32),
        action=rng.standard_normal((n_steps, 3)).astype(np.float32),
        reward=rng.standard_normal(n_steps).astype(np.float32),
        done=np.array([False] * (n_steps - 1) + [True], dtype=np.bool_),
        scenario_name=scenario,
    )


def test_trajectory_length_property() -> None:
    traj = _make_traj(50)
    assert traj.length == 50


def test_trajectory_rejects_mismatched_lengths() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        WMTrajectory(
            obs_raycast=rng.random((50, 28), dtype=np.float32),
            obs_ego=rng.random((49, 5), dtype=np.float32),  # off by one
            obs_goal=rng.random((50, 3), dtype=np.float32),
            obs_lane_sense=rng.random((50, 5), dtype=np.float32),
            action=rng.random((50, 3), dtype=np.float32),
            reward=rng.random(50, dtype=np.float32),
            done=np.zeros(50, dtype=np.bool_),
            scenario_name="x",
        )


def test_npz_roundtrip(tmp_path: Path) -> None:
    traj = _make_traj(50, scenario="overtaking")
    p = tmp_path / "ep_0.npz"
    traj.save_npz(p)
    loaded = WMTrajectory.load_npz(p)
    assert loaded.length == 50
    assert loaded.scenario_name == "overtaking"
    np.testing.assert_array_equal(loaded.obs_raycast, traj.obs_raycast)
    np.testing.assert_array_equal(loaded.action, traj.action)
    assert loaded.done.dtype == np.bool_


def test_replay_from_directory_recursive(tmp_path: Path) -> None:
    # Two scenarios, each with two episodes, in nested folders
    for scen in ("lane_follow", "cut_in"):
        sub = tmp_path / scen
        for i in range(2):
            _make_traj(40, scenario=scen).save_npz(sub / f"ep_{i}.npz")
    replay = WMReplay.from_directory(tmp_path)
    assert len(replay) == 4
    counts = replay.per_scenario_counts()
    assert counts == {"lane_follow": 2, "cut_in": 2}
    assert replay.total_steps() == 4 * 40


def test_replay_missing_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        WMReplay.from_directory(tmp_path / "does_not_exist")


def test_replay_empty_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        WMReplay.from_directory(tmp_path)


def test_sequence_sampler_returns_correct_shapes() -> None:
    replay = WMReplay([_make_traj(60), _make_traj(80, "static_avoidance")])
    sampler = SequenceSampler(replay, sequence_length=20, rng=np.random.default_rng(0))
    batch = sampler.sample_batch(batch_size=4)
    assert batch["obs_raycast"].shape == (4, 20, 28)
    assert batch["obs_ego"].shape == (4, 20, 5)
    assert batch["obs_goal"].shape == (4, 20, 3)
    assert batch["action"].shape == (4, 20, 3)
    assert batch["reward"].shape == (4, 20)
    assert batch["done"].shape == (4, 20)
    assert batch["done"].dtype == np.bool_


def test_sequence_sampler_excludes_short_episodes() -> None:
    short = _make_traj(10)
    long_ = _make_traj(100, "overtaking")
    replay = WMReplay([short, long_])
    sampler = SequenceSampler(replay, sequence_length=50, rng=np.random.default_rng(0))
    # Only the 100-step trajectory is eligible
    assert sampler._eligible == [1]
    # All sampled windows should come from "overtaking" — verify via determinism
    # of the sampler indices (we can't read scenario back from the batch, but
    # checking the eligible list is the strict statement here).


def test_sequence_sampler_raises_when_no_episode_long_enough() -> None:
    replay = WMReplay([_make_traj(10), _make_traj(20)])
    with pytest.raises(ValueError):
        SequenceSampler(replay, sequence_length=50)


def test_sequence_sampler_rejects_length_below_two() -> None:
    replay = WMReplay([_make_traj(50)])
    with pytest.raises(ValueError):
        SequenceSampler(replay, sequence_length=1)


def test_sequence_sampler_seeded_reproducibility() -> None:
    replay = WMReplay([_make_traj(80) for _ in range(3)])
    s1 = SequenceSampler(replay, sequence_length=20, rng=np.random.default_rng(42))
    s2 = SequenceSampler(replay, sequence_length=20, rng=np.random.default_rng(42))
    b1 = s1.sample_batch(batch_size=8)
    b2 = s2.sample_batch(batch_size=8)
    np.testing.assert_array_equal(b1["obs_raycast"], b2["obs_raycast"])
    np.testing.assert_array_equal(b1["action"], b2["action"])
