"""Mixed-scenario replay for World Model training (Phase 4 iter 2).

Per the Phase 4 architecture decision the World Model is *unified*: a single
RSSM trained on episodes from all 7 scenarios. This module owns the on-disk
format (NPZ per episode) and the in-memory ``SequenceSampler`` that yields
fixed-length training windows.

Schema per ``WMTrajectory``::

    obs_raycast : (T, raycast_dim)  float32, normalized in [0, 1]
    obs_ego     : (T, ego_dim)      float32, in [-1, 1]
    obs_goal    : (T, goal_dim)     float32, in [-1, 1]
    action      : (T, action_dim)   float32
    reward      : (T,)              float32
    done        : (T,)              bool — True only at terminal step
    scenario_name : str             metadata
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class WMTrajectory:
    obs_raycast: np.ndarray
    obs_ego: np.ndarray
    obs_goal: np.ndarray
    obs_lane_sense: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    done: np.ndarray
    scenario_name: str

    def __post_init__(self) -> None:
        n_steps = self.obs_raycast.shape[0]
        for name, arr, expected_ndim in (
            ("obs_raycast", self.obs_raycast, 2),
            ("obs_ego", self.obs_ego, 2),
            ("obs_goal", self.obs_goal, 2),
            ("obs_lane_sense", self.obs_lane_sense, 2),
            ("action", self.action, 2),
            ("reward", self.reward, 1),
            ("done", self.done, 1),
        ):
            if arr.ndim != expected_ndim:
                raise ValueError(f"{name}.ndim={arr.ndim}, expected {expected_ndim}")
            if arr.shape[0] != n_steps:
                raise ValueError(
                    f"{name} length {arr.shape[0]} != obs_raycast length {n_steps}"
                )

    @property
    def length(self) -> int:
        return int(self.obs_raycast.shape[0])

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            obs_raycast=self.obs_raycast.astype(np.float32, copy=False),
            obs_ego=self.obs_ego.astype(np.float32, copy=False),
            obs_goal=self.obs_goal.astype(np.float32, copy=False),
            obs_lane_sense=self.obs_lane_sense.astype(np.float32, copy=False),
            action=self.action.astype(np.float32, copy=False),
            reward=self.reward.astype(np.float32, copy=False),
            done=self.done.astype(np.bool_, copy=False),
            scenario_name=np.array(self.scenario_name),
        )

    @classmethod
    def load_npz(cls, path: Path) -> WMTrajectory:
        data = np.load(path, allow_pickle=False)
        return cls(
            obs_raycast=data["obs_raycast"],
            obs_ego=data["obs_ego"],
            obs_goal=data["obs_goal"],
            obs_lane_sense=data["obs_lane_sense"],
            action=data["action"],
            reward=data["reward"],
            done=data["done"],
            scenario_name=str(data["scenario_name"]),
        )


class WMReplay:
    """In-memory collection of trajectories spanning multiple scenarios."""

    def __init__(self, trajectories: list[WMTrajectory]) -> None:
        self.trajectories = list(trajectories)

    @classmethod
    def from_directory(cls, root: Path) -> WMReplay:
        """Load every ``*.npz`` under ``root`` (recursive). Filename layout is
        ``<root>/<scenario>/<episode>.npz`` but any nested layout works."""
        if not root.exists():
            raise FileNotFoundError(f"replay directory not found: {root}")
        files = sorted(root.rglob("*.npz"))
        if not files:
            raise ValueError(f"no .npz episodes found under {root}")
        trajs = [WMTrajectory.load_npz(f) for f in files]
        return cls(trajs)

    def total_steps(self) -> int:
        return sum(t.length for t in self.trajectories)

    def per_scenario_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.trajectories:
            out[t.scenario_name] = out.get(t.scenario_name, 0) + 1
        return out

    def __len__(self) -> int:
        return len(self.trajectories)


class SequenceSampler:
    """Uniformly sample fixed-length windows across all trajectories.

    Episodes shorter than ``sequence_length`` are excluded; valid start
    indices are ``[0, length - sequence_length]`` inclusive.
    """

    def __init__(
        self,
        replay: WMReplay,
        sequence_length: int,
        rng: np.random.Generator | None = None,
    ) -> None:
        if sequence_length < 2:
            raise ValueError(f"sequence_length must be >= 2, got {sequence_length}")
        self.replay = replay
        self.sequence_length = sequence_length
        self._rng = rng if rng is not None else np.random.default_rng()

        # Pre-compute (episode_idx, n_valid_starts) for episodes long enough.
        self._eligible: list[int] = []
        self._n_starts: list[int] = []
        for i, t in enumerate(replay.trajectories):
            n = t.length - sequence_length + 1
            if n > 0:
                self._eligible.append(i)
                self._n_starts.append(n)
        if not self._eligible:
            raise ValueError(
                f"no trajectories of length >= {sequence_length} in replay"
            )
        self._weights = np.asarray(self._n_starts, dtype=np.float64)
        self._weights /= self._weights.sum()

    def sample_batch(self, batch_size: int) -> dict[str, np.ndarray]:
        seq_len = self.sequence_length
        ep_picks = self._rng.choice(
            len(self._eligible), size=batch_size, p=self._weights
        )
        out: dict[str, list[np.ndarray]] = {
            "obs_raycast": [],
            "obs_ego": [],
            "obs_goal": [],
            "obs_lane_sense": [],
            "action": [],
            "reward": [],
            "done": [],
        }
        for k in ep_picks:
            ep_idx = self._eligible[int(k)]
            traj = self.replay.trajectories[ep_idx]
            start = int(self._rng.integers(0, self._n_starts[int(k)]))
            sl = slice(start, start + seq_len)
            out["obs_raycast"].append(traj.obs_raycast[sl])
            out["obs_ego"].append(traj.obs_ego[sl])
            out["obs_goal"].append(traj.obs_goal[sl])
            out["obs_lane_sense"].append(traj.obs_lane_sense[sl])
            out["action"].append(traj.action[sl])
            out["reward"].append(traj.reward[sl])
            out["done"].append(traj.done[sl])
        return {k: np.stack(v, axis=0) for k, v in out.items()}
