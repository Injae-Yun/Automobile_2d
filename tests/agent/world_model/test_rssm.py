"""RSSM forward / shape / gradient unit tests (no training loop)."""
from __future__ import annotations

import torch

from src.agent.world_model import (
    ContinueHead,
    Decoder,
    Encoder,
    RewardHead,
    RSSMConfig,
    RSSMCore,
    WorldModel,
)


def _small_cfg() -> RSSMConfig:
    """Tiny config so tests run in <1s."""
    return RSSMConfig(
        deter_dim=16,
        stoch_dim=4,
        embed_dim=16,
        mlp_hidden=16,
        mlp_layers=2,
        sequence_length=8,
        batch_size=4,
    )


def _make_obs_batch(cfg: RSSMConfig, batch: int, time_steps: int) -> dict[str, torch.Tensor]:
    return {
        "raycast": torch.rand(batch, time_steps, cfg.obs_raycast_dim),
        "ego_state": torch.randn(batch, time_steps, cfg.obs_ego_dim),
        "goal_relative": torch.randn(batch, time_steps, cfg.obs_goal_dim),
        "lane_sense": torch.randn(batch, time_steps, cfg.obs_lane_sense_dim),
    }


def test_encoder_output_shape() -> None:
    cfg = _small_cfg()
    enc = Encoder(cfg)
    obs = _make_obs_batch(cfg, batch=3, time_steps=5)
    out = enc(obs)
    assert out.shape == (3, 5, cfg.embed_dim)


def test_rssm_core_observe_shapes() -> None:
    cfg = _small_cfg()
    core = RSSMCore(cfg)
    batch, time_steps = 4, 8
    action_seq = torch.randn(batch, time_steps, cfg.action_dim)
    embed_seq = torch.randn(batch, time_steps, cfg.embed_dim)
    out = core.observe(action_seq, embed_seq)
    for key, expected_last in (
        ("h", cfg.deter_dim),
        ("z", cfg.stoch_dim),
        ("prior_mean", cfg.stoch_dim),
        ("prior_std", cfg.stoch_dim),
        ("post_mean", cfg.stoch_dim),
        ("post_std", cfg.stoch_dim),
    ):
        assert out[key].shape == (batch, time_steps, expected_last), key
    # std must be strictly positive (softplus + min)
    assert (out["prior_std"] > 0).all()
    assert (out["post_std"] > 0).all()


def test_rssm_core_imagine_matches_observe_shapes() -> None:
    cfg = _small_cfg()
    core = RSSMCore(cfg)
    batch, time_steps = 2, 6
    init = core.initial_state(batch, torch.device("cpu"))
    actions = torch.randn(batch, time_steps, cfg.action_dim)
    out = core.imagine(actions, init)
    assert out["h"].shape == (batch, time_steps, cfg.deter_dim)
    assert out["z"].shape == (batch, time_steps, cfg.stoch_dim)
    assert "post_mean" not in out  # imagination uses prior only


def test_decoder_output_shapes() -> None:
    cfg = _small_cfg()
    dec = Decoder(cfg)
    feat = torch.randn(2, 5, cfg.feat_dim)
    out = dec(feat)
    assert out["raycast"].shape == (2, 5, cfg.obs_raycast_dim)
    assert out["ego_state"].shape == (2, 5, cfg.obs_ego_dim)
    assert out["goal_relative"].shape == (2, 5, cfg.obs_goal_dim)
    assert out["lane_sense"].shape == (2, 5, cfg.obs_lane_sense_dim)


def test_reward_and_continue_heads_squeeze_last_dim() -> None:
    cfg = _small_cfg()
    feat = torch.randn(3, 7, cfg.feat_dim)
    assert RewardHead(cfg)(feat).shape == (3, 7)
    assert ContinueHead(cfg)(feat).shape == (3, 7)


def test_world_model_forward_returns_full_dict() -> None:
    cfg = _small_cfg()
    wm = WorldModel(cfg)
    batch, time_steps = 2, 8
    obs = _make_obs_batch(cfg, batch=batch, time_steps=time_steps)
    actions = torch.randn(batch, time_steps, cfg.action_dim)
    out = wm(obs, actions)
    assert out["feat"].shape == (batch, time_steps, cfg.feat_dim)
    assert out["reward_pred"].shape == (batch, time_steps)
    assert out["continue_logits"].shape == (batch, time_steps)
    recon = out["recon"]
    assert isinstance(recon, dict)
    assert recon["raycast"].shape == (batch, time_steps, cfg.obs_raycast_dim)


def test_world_model_gradient_flows_to_all_params() -> None:
    """Recon + reward + continue summed → backward; every parameter should
    have a non-None gradient."""
    cfg = _small_cfg()
    wm = WorldModel(cfg)
    obs = _make_obs_batch(cfg, batch=2, time_steps=6)
    actions = torch.randn(2, 6, cfg.action_dim)
    out = wm(obs, actions)

    recon_loss = sum(
        (out["recon"][k] - obs[k]).pow(2).mean()
        for k in ("raycast", "ego_state", "goal_relative", "lane_sense")
    )
    reward_loss = out["reward_pred"].pow(2).mean()
    cont_loss = out["continue_logits"].pow(2).mean()
    # Pull KL into the loss too so prior/posterior nets get gradient.
    kl = (
        ((out["post_mean"] - out["prior_mean"]) ** 2 / (out["prior_std"] ** 2 + 1e-6))
        .mean()
    )
    total = recon_loss + reward_loss + cont_loss + kl
    total.backward()

    missing = [n for n, p in wm.named_parameters() if p.grad is None]
    assert not missing, f"params with no gradient: {missing}"


def test_initial_state_shape_and_zeros() -> None:
    cfg = _small_cfg()
    core = RSSMCore(cfg)
    state = core.initial_state(batch_size=5, device=torch.device("cpu"))
    assert state["h"].shape == (5, cfg.deter_dim)
    assert state["z"].shape == (5, cfg.stoch_dim)
    assert torch.all(state["h"] == 0)
    assert torch.all(state["z"] == 0)


# ----- Discrete latent (DreamerV3 Stage 2) -----------------------------------

def _small_discrete_cfg() -> RSSMConfig:
    """Tiny discrete-mode config: 4 groups × 4 classes = stoch_dim 16."""
    return RSSMConfig(
        deter_dim=16,
        stoch_dim=16,
        embed_dim=16,
        mlp_hidden=16,
        mlp_layers=2,
        sequence_length=8,
        batch_size=4,
        use_discrete_latent=True,
        discrete_groups=4,
        discrete_classes=4,
    )


def test_discrete_observe_returns_logits_and_one_hot_z() -> None:
    cfg = _small_discrete_cfg()
    core = RSSMCore(cfg)
    batch, time_steps = 2, 5
    actions = torch.randn(batch, time_steps, cfg.action_dim)
    embed = torch.randn(batch, time_steps, cfg.embed_dim)
    out = core.observe(actions, embed)
    assert out["h"].shape == (batch, time_steps, cfg.deter_dim)
    # z is flat one-hot; shape == G*C and per-group sums = 1.
    assert out["z"].shape == (batch, time_steps, cfg.stoch_dim)
    z_grouped = out["z"].reshape(
        batch, time_steps, cfg.discrete_groups, cfg.discrete_classes
    )
    assert torch.allclose(z_grouped.sum(dim=-1), torch.ones_like(z_grouped.sum(dim=-1)))
    # Logits stored in (B, T, G, C) form for KL.
    for k in ("prior_logits", "post_logits"):
        assert out[k].shape == (
            batch,
            time_steps,
            cfg.discrete_groups,
            cfg.discrete_classes,
        )
    assert "post_mean" not in out and "prior_mean" not in out


def test_discrete_imagine_returns_one_hot_z() -> None:
    cfg = _small_discrete_cfg()
    core = RSSMCore(cfg)
    batch, time_steps = 2, 4
    init = core.initial_state(batch, torch.device("cpu"))
    actions = torch.randn(batch, time_steps, cfg.action_dim)
    out = core.imagine(actions, init)
    assert out["z"].shape == (batch, time_steps, cfg.stoch_dim)
    z_grouped = out["z"].reshape(
        batch, time_steps, cfg.discrete_groups, cfg.discrete_classes
    )
    assert torch.allclose(z_grouped.sum(dim=-1), torch.ones_like(z_grouped.sum(dim=-1)))
    assert out["prior_logits"].shape == (
        batch,
        time_steps,
        cfg.discrete_groups,
        cfg.discrete_classes,
    )


def test_discrete_world_model_forward_runs() -> None:
    cfg = _small_discrete_cfg()
    wm = WorldModel(cfg)
    batch, time_steps = 2, 6
    obs = _make_obs_batch(cfg, batch=batch, time_steps=time_steps)
    actions = torch.randn(batch, time_steps, cfg.action_dim)
    out = wm(obs, actions)
    assert out["feat"].shape == (batch, time_steps, cfg.feat_dim)
    assert out["reward_pred"].shape == (batch, time_steps)
    assert "post_logits" in out and "prior_logits" in out


def test_discrete_straight_through_passes_gradient() -> None:
    """One-hot sample is non-differentiable, but STE routes gradient through
    the underlying softmax probabilities."""
    cfg = _small_discrete_cfg()
    core = RSSMCore(cfg)
    batch, time_steps = 2, 4
    actions = torch.randn(batch, time_steps, cfg.action_dim)
    embed = torch.randn(batch, time_steps, cfg.embed_dim, requires_grad=True)
    out = core.observe(actions, embed)
    out["z"].sum().backward()
    assert embed.grad is not None and embed.grad.abs().sum() > 0
