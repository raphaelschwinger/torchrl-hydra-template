"""DreamerV3 built from TorchRL's components (algorithm=dreamer_torchrl).

The numeric check against the official JAX code is
    scripts/lena_dreamer/official_parity.py OFFICIAL impl=torchrl
"""

import io

import pytest
import torch
from tensordict import TensorDict
from torchrl.data import Bounded, Composite, OneHot, Unbounded

from src.algorithms.dreamer.model import DreamerV3TorchRL
from tests.conftest import load_experiment_cfg

B, T, ACTIONS, STATE, DETER = 2, 6, 5, 32 * 8, 64
SMALL = [
    "algorithm=dreamer_torchrl", "trainer=cpu", "model.deter=64", "model.hidden=64",
    "model.discrete=8", "model.depth=8", "model.units=64",
    "algorithm.dreamer_config.device=cpu", "algorithm.dreamer_config.imag_horizon=3",
    "algorithm.dreamer_config.warmup=0",
]


def _model(kind, **overrides):
    torch.manual_seed(0)
    experiment = "dreamer/dmc" if kind == "vector" else "dreamer/atari100k"
    cfg = load_experiment_cfg(experiment, SMALL).algorithm.dreamer_config
    if kind == "vector":
        spaces, action = Composite(observation=Unbounded((7,))), Bounded(-1, 1, (ACTIONS,))
    else:
        cfg.image_networks = kind
        spaces, action = Composite(image=Unbounded((3, 64, 64))), OneHot(ACTIONS)
    cfg.merge_with(overrides)
    return DreamerV3TorchRL(cfg, spaces, action)


def _batch(kind):
    g = torch.Generator().manual_seed(1)
    first = torch.zeros(B, T, 1, dtype=torch.bool)
    last = first.clone()
    last[0, 2] = first[0, 3] = True
    obs = {"observation": torch.randn(B, T, 7, generator=g)} if kind == "vector" else {
        "image": torch.rand(B, T, 3, 64, 64, generator=g)}
    data = TensorDict(
        {**obs, "action": torch.eye(ACTIONS)[torch.randint(0, ACTIONS, (B, T), generator=g)],
         "reward": torch.randn(B, T, 1, generator=g), "is_first": first, "is_last": last,
         "is_terminal": last.clone()}, (B, T))
    return data, (torch.zeros(B, STATE), torch.zeros(B, DETER))


@pytest.mark.parametrize("kind", ["torchrl", "official", "vector"])
def test_update_trains_every_part_and_moves_the_slow_critic(kind):
    model, (data, initial) = _model(kind), _batch(kind)
    params = [p for g in model.optimizer.param_groups for p in g["params"] if p.requires_grad]
    before = [p.detach().clone() for p in params]
    slow = model._parts.value_loss.target_value_model_params
    slow_before = slow.data.clone()
    # The reward and value heads start at zero, so what is behind them moves later.
    for _ in range(3):
        (stoch, deter), metrics = model.update(data, initial)
    assert stoch.shape == (B, T, STATE) and deter.shape == (B, T, DETER)
    assert not stoch.requires_grad
    assert all(torch.as_tensor(v).isfinite().all() for v in metrics.values())
    assert all(not torch.equal(p, b) for p, b in zip(params, before))
    assert any((a != b).any() for a, b in zip(
        slow.data.values(True, True), slow_before.values(True, True)))


@pytest.mark.parametrize("kind", ["torchrl", "vector"])
def test_act_forgets_the_past_on_a_reset_only(kind):
    model, (data, _) = _model(kind), _batch(kind)
    obs = data[:, 0].select(model._obs_key)
    fresh = model.get_initial_state(B)
    used = fresh.apply(torch.ones_like)

    def deter(state, first):
        obs["is_first"] = torch.full((B, 1), first)
        action, new = model.act(obs, state, eval=True)
        assert action.shape == (B, ACTIONS)
        return new["deter"]

    torch.testing.assert_close(deter(used, True), deter(fresh, True))
    assert not torch.allclose(deter(used, False), deter(fresh, False))


def test_carry_is_dropped_at_an_episode_start_inside_a_sequence():
    model, (data, initial) = _model("torchrl"), _batch("torchrl")
    rollout = model.loss_module.model_loss.world_model[:2]
    other = data.clone()
    other["action"][0, 1:3] = other["action"][0, 1:3].roll(1, -1)
    with torch.no_grad():
        a, b = (rollout(model._to_sample(d, initial))["next", "belief"] for d in (data, other))
    assert not torch.allclose(a[0, 2], b[0, 2])     # same episode: the action matters
    torch.testing.assert_close(a[0, 3], b[0, 3])    # first step of the next episode


def test_checkpoint_resumes_the_same_update():
    data, initial = _batch("torchrl")
    a, b = _model("torchrl"), _model("torchrl")
    a.update(data, initial)
    # Through a file, as a real checkpoint: in memory the optimiser would share its state.
    file = io.BytesIO()
    torch.save((a.state_dict(), a.optim_state_dict()), file)
    file.seek(0)
    params, optim = torch.load(file, weights_only=False)
    b.load_state_dict(params)
    b.load_optim_state_dict(optim)
    for model in (a, b):
        torch.manual_seed(3)
        model.update(data, initial)
    for x, y in zip(a.state_dict().values(), b.state_dict().values()):
        if isinstance(x, torch.Tensor):
            torch.testing.assert_close(x, y)


def test_video_pred_shape():
    data, initial = _batch("torchrl")
    assert _model("torchrl").video_pred(data, initial).shape == (B, T, 3, 192, 64)


@pytest.mark.parametrize("override", [
    {"perf": {"amp": "fp16"}}, {"slow_target_update": 2}, {"loss_scales": {"policy": 0.5}},
    {"image_networks": "resnet"},
])
def test_unsupported_settings_are_rejected(override):
    with pytest.raises(ValueError):
        _model("torchrl", **override)


@pytest.mark.parametrize("experiment", ["dreamer/atari100k", "dreamer/dmc"])
def test_smoke_training(experiment):
    if experiment == "dreamer/atari100k":
        pytest.importorskip("ale_py")
    from src.train import _train
    from tests.test_smoke import _dreamer_overrides

    assert isinstance(
        _train(load_experiment_cfg(experiment, ["algorithm=dreamer_torchrl", *_dreamer_overrides()])), dict)
