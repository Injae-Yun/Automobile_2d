"""Phase 6.B-6 — supervised pre-training of the selector policy.

Loads ``selector_supervised_data.npz`` (rule-selector trace) and trains an
SB3 PPO model's actor head via cross-entropy. The SB3 model's own
PPO.learn() is *not* called here; instead we run a small PyTorch loop on
``model.policy.parameters()`` so the resulting checkpoint is a valid SB3
model usable both by ``LearnedSelector`` and as a warm start for further
PPO RL fine-tuning (Phase 6.B-7).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

CKPT_ROOT = Path("runs/04_phase5_ppo_curved_4key")
DATA_PATH = CKPT_ROOT / "selector_supervised_data.npz"
OUT_DIR = CKPT_ROOT / "selector_supervised"


def make_dummy_env(obs_dim: int, n_actions: int):
    """SB3 needs an env to construct its policy networks. We never step it —
    it only contributes its observation/action spaces."""

    import gymnasium as gym

    class _Dummy(gym.Env):
        observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        action_space = spaces.Discrete(n_actions)

        def reset(self, *, seed=None, options=None):
            return np.zeros(obs_dim, dtype=np.float32), {}

        def step(self, action):
            return (
                np.zeros(obs_dim, dtype=np.float32),
                0.0,
                True,
                False,
                {},
            )

    return DummyVecEnv([lambda: _Dummy()])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {DATA_PATH} ...")
    data = np.load(DATA_PATH, allow_pickle=True)
    X = data["obs"]
    y = data["action"]
    skill_names = list(data["skill_names"])
    n_actions = len(skill_names)
    obs_dim = X.shape[1]
    print(f"  obs: {X.shape}  action: {y.shape}  skills: {skill_names}")

    # train/val split
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    n_val = int(len(X) * args.val_frac)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    X_train = torch.tensor(X[train_idx], device=args.device)
    y_train = torch.tensor(y[train_idx], device=args.device, dtype=torch.long)
    X_val = torch.tensor(X[val_idx], device=args.device)
    y_val = torch.tensor(y[val_idx], device=args.device, dtype=torch.long)

    # Class weights to counter the rule selector's lopsided dispatch
    # (cruise_control 53%, lane_follow 25%, sudden_brake 13%, lane_change 9%,
    # 0% for cut_in / overtaking / static_avoidance). Without weighting, the
    # supervised model would essentially never emit logits favoring the
    # under-represented classes; downstream RL fine-tuning then has no
    # gradient to escape that.
    counts = np.bincount(y, minlength=n_actions)
    inv = 1.0 / np.clip(counts, 1, None)
    class_weights = inv / inv.sum() * n_actions
    print(f"  class counts: {counts.tolist()}")
    print(f"  class weights: {class_weights.round(2).tolist()}")
    cw = torch.tensor(class_weights, device=args.device, dtype=torch.float32)

    # Build SB3 PPO with the same arch as v1/v2 so the resulting checkpoint
    # is drop-in for LearnedSelector and PPO.learn() fine-tune.
    vec = make_dummy_env(obs_dim, n_actions)
    model = PPO(
        "MlpPolicy",
        vec,
        learning_rate=args.lr,
        n_steps=8,
        batch_size=8,
        device=args.device,
        verbose=0,
        seed=42,
    )
    policy = model.policy

    # Optimize only the action-side parameters (the policy MLP + action_net).
    # Value head still trains during RL; here we leave it untouched.
    actor_params = []
    for name, p in policy.named_parameters():
        if "value_net" in name:
            continue
        actor_params.append(p)
    opt = torch.optim.AdamW(actor_params, lr=args.lr)

    n_train = len(X_train)
    print(f"Training: {n_train} steps, val {len(X_val)}, "
          f"batch {args.batch_size}, epochs {args.epochs}")

    for epoch in range(args.epochs):
        policy.train()
        perm_e = torch.randperm(n_train, device=args.device)
        total_loss = 0.0
        n_correct = 0
        n_seen = 0
        for i in range(0, n_train, args.batch_size):
            idx = perm_e[i : i + args.batch_size]
            xb, yb = X_train[idx], y_train[idx]
            features = policy.extract_features(xb)
            if isinstance(features, tuple):
                pi_features = features[0]
            else:
                pi_features = features
            latent_pi = policy.mlp_extractor.forward_actor(pi_features)
            logits = policy.action_net(latent_pi)
            loss = F.cross_entropy(logits, yb, weight=cw)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss) * len(idx)
            pred = logits.argmax(dim=-1)
            n_correct += int((pred == yb).sum())
            n_seen += len(idx)

        # Validation
        policy.eval()
        with torch.no_grad():
            features = policy.extract_features(X_val)
            if isinstance(features, tuple):
                pi_features = features[0]
            else:
                pi_features = features
            latent_pi = policy.mlp_extractor.forward_actor(pi_features)
            val_logits = policy.action_net(latent_pi)
            val_loss = F.cross_entropy(val_logits, y_val, weight=cw)
            val_pred = val_logits.argmax(dim=-1)
            val_acc = float((val_pred == y_val).float().mean())
            # Per-class accuracy
            per_class_acc = []
            for k in range(n_actions):
                mask = y_val == k
                if mask.sum() == 0:
                    per_class_acc.append(float("nan"))
                else:
                    per_class_acc.append(
                        float((val_pred[mask] == k).float().mean())
                    )

        train_loss = total_loss / n_seen
        train_acc = n_correct / n_seen
        cls_str = " ".join(
            f"{n[:9]}={a:.2f}" if not np.isnan(a) else f"{n[:9]}=N/A"
            for n, a in zip(skill_names, per_class_acc)
        )
        print(
            f"  ep{epoch+1:2d}/{args.epochs}: train_loss={train_loss:.4f} "
            f"acc={train_acc:.3f} | val_loss={float(val_loss):.4f} "
            f"acc={val_acc:.3f} | {cls_str}"
        )

    out_path = OUT_DIR / "best_model"
    model.save(str(out_path))
    print(f"\nSaved supervised model: {out_path}.zip")


if __name__ == "__main__":
    main()
