"""DreamerV3, its variants, and the hooks a variant is built from.

The numeric check against the official JAX code is
    scripts/lena_dreamer/official_parity.py OFFICIAL
"""

import copy
import io

import pytest
import torch
import torch.nn.functional as F
from hydra.utils import get_class
from omegaconf import OmegaConf
from tensordict import TensorDict
from torchrl.data import Bounded, Composite, OneHot, Unbounded
from torchrl.modules import RSSMPriorV3, SymExpTwoHot

from src.algorithms.dreamer.model import DreamerV3
from src.algorithms.dreamer.model.dreamerpro import random_translate, sinkhorn
from src.algorithms.dreamer.model.r2dreamer import barlow_loss
from src.components.ema import polyak_update
from tests.conftest import load_experiment_cfg

B, T, ACTIONS, STATE, DETER = 2, 6, 5, 32 * 8, 64
SMALL = [
    "trainer=cpu", "model.deter=64", "model.hidden=64",
    "model.discrete=8", "model.depth=8", "model.units=64",
    "algorithm.dreamer_config.device=cpu", "algorithm.dreamer_config.imag_horizon=3",
    "algorithm.dreamer_config.warmup=0",
]


def _model(kind="torchrl", algorithm="dreamer", cls=None, **overrides):
    torch.manual_seed(0)
    experiment = "dreamer/dmc" if kind == "vector" else "dreamer/atari100k"
    cfg = load_experiment_cfg(experiment, [f"algorithm={algorithm}", *SMALL]).algorithm.dreamer_config
    OmegaConf.set_struct(cfg, False)
    if kind == "vector":
        spaces, action = Composite(observation=Unbounded((7,))), Bounded(-1, 1, (ACTIONS,))
    else:
        cfg.image_networks = kind
        spaces, action = Composite(image=Unbounded((3, 64, 64))), OneHot(ACTIONS)
    cfg.merge_with(overrides)
    return (cls or get_class(cfg._target_))(cfg, spaces, action)


def _batch(kind="torchrl"):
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
    before = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
    slow_before = model.slow_critic.data.clone()
    # The reward and value heads start at zero, so what is behind them moves later.
    for _ in range(3):
        (stoch, deter), metrics = model.update(data, initial)
    assert stoch.shape == (B, T, STATE) and deter.shape == (B, T, DETER)
    assert not stoch.requires_grad
    assert all(torch.as_tensor(v).isfinite().all() for v in metrics.values())
    params = dict(model.named_parameters())
    assert all(not torch.equal(params[k], b) for k, b in before.items())
    assert any((a != b).any() for a, b in zip(
        model.slow_critic.data.values(True, True), slow_before.values(True, True)))


@pytest.mark.parametrize("kind", ["torchrl", "vector"])
def test_act_forgets_the_past_on_a_reset_only(kind):
    model, (data, _) = _model(kind), _batch(kind)
    obs = data[:, 0].select(model.obs_key)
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
    other = data.clone()
    other["action"][0, 1:3] = other["action"][0, 1:3].roll(1, -1)
    with torch.no_grad():
        a, b = (model.observe(model._to_sample(d, initial))["next", "belief"] for d in (data, other))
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
    {"perf": {"amp": "fp16"}}, {"loss_scales": {"policy": 0.5}}, {"image_networks": "resnet"},
])
def test_unsupported_settings_are_rejected(override):
    with pytest.raises(ValueError):
        _model("torchrl", **override)


# ----------------------------------------------------------------------
# Variants
# ----------------------------------------------------------------------


@pytest.mark.parametrize("algorithm,loss,overrides", [
    ("r2dreamer", "barlow", {}),
    ("r2dreamer", "infonce", {"loss_scales": {"barlow": 0.0, "infonce": 1.0}}),
    ("dreamerpro", "swav", {"dreamer_pro": {"num_prototypes": 20, "freeze_prototypes_iters": 1}}),
])
def test_variant_trains_every_part_without_a_decoder(algorithm, loss, overrides):
    model, (data, initial) = _model(algorithm=algorithm, **overrides), _batch()
    assert model.decoder is None and not model.renders_video
    before = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
    for _ in range(3):
        _, metrics = model.update(data, initial)
    assert metrics[f"loss/{loss}"].isfinite() and "loss/image" not in metrics
    params = dict(model.named_parameters())
    assert all(not torch.equal(params[k], b) for k, b in before.items())


def test_r2dreamer_runs_on_vectors_and_with_a_decoder():
    for kind in ("vector", "torchrl"):
        model = _model(kind, "r2dreamer", loss_scales={"recon": 1.0})
        _, metrics = model.update(*_batch(kind))
        assert {f"loss/{model.obs_key}", "loss/barlow"} <= set(metrics)


def test_barlow_loss_wants_the_identity():
    x = torch.randn(64, 8).double()
    x = torch.linalg.qr(x - x.mean(0))[0] * 63**0.5   # zero mean, unit variance, decorrelated
    c = 63 / 64   # std() divides by N - 1, the correlation by N
    torch.testing.assert_close(barlow_loss(x, x, 0.1), torch.tensor(8 * (c - 1) ** 2).double())
    swapped = x.roll(1, 1)
    torch.testing.assert_close(
        barlow_loss(x, swapped, 0.1), torch.tensor(8.0 + 0.1 * 8 * c**2).double())


def test_sinkhorn_balances_the_prototypes():
    q = sinkhorn(torch.randn(5, 2, 50), eps=0.5, iters=200)
    torch.testing.assert_close(q.sum(0), torch.ones(2, 50))
    torch.testing.assert_close(q.sum((1, 2)), torch.full((5,), 20.0), rtol=1e-3, atol=0)


def test_random_translate_shifts_whole_pixels():
    torch.manual_seed(0)
    x = torch.rand(3, 4, 2, 16, 16)
    for bilinear in (True, False):
        for same in (True, False):
            out = random_translate(x, 3, same_across_time=same, bilinear=bilinear)
            shifts = []
            for b in range(3):
                for t in range(4):
                    padded = F.pad(x[b, t][None], (3,) * 4, "replicate")[0]
                    hits = [(i, j) for i in range(7) for j in range(7) if torch.allclose(
                        padded[:, i:i + 16, j:j + 16], out[b, t], atol=1e-4)]
                    assert len(hits) == 1
                    shifts.append(hits[0])
            assert len(set(shifts)) > 1
            if same:
                assert all(len(set(shifts[4 * b:4 * b + 4])) == 1 for b in range(3))


def test_dreamerpro_moves_prototypes_only_after_the_freeze_also_when_resumed():
    data, initial = _batch()
    small = {"dreamer_pro": {"num_prototypes": 20, "freeze_prototypes_iters": 3}}
    model = _model(algorithm="dreamerpro", **small)

    def moved():
        """Whether the optimiser moved them, apart from the renormalisation."""
        before = F.normalize(model.prototypes.detach().clone(), dim=-1)
        model.update(data, initial)
        return not torch.allclose(model.prototypes, before, atol=1e-7, rtol=0)

    assert not moved()
    params, optim = copy.deepcopy((model.state_dict(), model.optim_state_dict()))
    model = _model(algorithm="dreamerpro", **small)
    model.load_state_dict(params)
    model.load_optim_state_dict(optim)
    assert not moved()
    assert moved()


class _DeterPrediction(DreamerV3):
    """Dreamer-CDP: predict the embedding from the belief; the decoder is a probe."""

    def build_extra(self, config):
        self.predictor = torch.nn.Linear(self.belief_dim, self.embed_dim)

    def representation_losses(self, post):
        prediction = self.predictor(post["next", "belief"])
        target = post["next", "encoded_latents"].detach()
        return {"dyn_deter": 1 - F.cosine_similarity(prediction, target, dim=-1).mean()}, {}


class _BatchNormProjector(torch.nn.Module):
    def __init__(self, size, out):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(size, out), torch.nn.BatchNorm1d(out), torch.nn.Linear(out, out))

    def forward(self, x):
        return self.net(x.flatten(0, -2)).unflatten(0, x.shape[:-1])


class _LatentPrediction(DreamerV3):
    """The parts of a JEPA world model: an encoder with a batch-normalised projector,
    open-loop prediction of an EMA encoder's targets, and value gradients through it."""

    def build_encoder(self, config, obs_shape):
        encoder, size = super().build_encoder(config, obs_shape)
        return torch.nn.Sequential(encoder, _BatchNormProjector(size, 32)), 32

    def build_extra(self, config):
        self.target = copy.deepcopy(self.encoder).requires_grad_(False)
        self.bins = SymExpTwoHot(255)
        self.predictor = torch.nn.Linear(self.belief_dim, self.embed_dim)

    def before_update(self, sample):
        polyak_update(self.encoder.parameters(), self.target.parameters(), 0.5)

    def representation_losses(self, post):
        with torch.no_grad():
            target = self.target(post["next", self.obs_key])
        state, belief = post["next", "state"][:, :-1], post["next", "belief"][:, :-1]
        _, state, belief = self.prior(state, belief, post["action"][:, 1:])
        same_episode = ~post["is_init"][:, 1:]
        jepa = ((self.predictor(belief) - target[:, 1:]).square() * same_episode).mean()
        value = self.slow_value(post["next", "belief"], post["next", "state"])[:, 1:]
        unroll = self.bins.loss(self.critic(belief, state).float(), value).mean()
        return {"jepa": jepa, "unroll": unroll}, {"embed_std": target.std()}


def test_a_variant_can_probe_and_set_learning_rates():
    """What Dreamer-CDP needs."""
    data, initial = _batch()
    lrs = {"encoder": 1e-5, "prior": 4e-4, "posterior": 4e-4, "predictor": 4e-4}
    model = _model(cls=_DeterPrediction, loss_scales={"dyn_deter": 500.0},
                   decoder={"detach": True}, module_lrs=lrs)
    groups = model.optimizer.param_groups
    assert [g["lr"] for g in groups] == [4e-5, *lrs.values()]
    ids = [id(p) for g in groups for p in g["params"]]
    assert sorted(ids) == sorted(id(p) for p in model.parameters() if p.requires_grad)
    _, metrics = model.update(data, initial)
    assert 0 < metrics["loss/dyn_deter"] < 2 and metrics["loss/image"] > 0
    assert model.renders_video

    # Only the decoder learns from the reconstruction.
    model = _model(decoder={"detach": True}, loss_scales={
        "rew": 0.0, "con": 0.0, "dyn": 0.0, "rep": 0.0, "repval": 0.0})
    model.update(data, initial)
    assert any(p.grad.any() for p in model.decoder.parameters())
    assert not any(p.grad is not None and p.grad.any() for p in model.encoder.parameters())


def test_a_variant_can_replace_the_encoder_and_roll_out_the_prior():
    """What DreamJEPA needs."""
    data, initial = _batch()
    model = _model(cls=_LatentPrediction, loss_scales={"recon": 0.0, "jepa": 1.0, "unroll": 1.0})
    target = [p.clone() for p in model.target.parameters()]
    before = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
    for _ in range(3):
        _, metrics = model.update(data, initial)
    assert {"loss/jepa", "loss/unroll", "embed_std"} <= set(metrics)
    params = dict(model.named_parameters())
    assert all(not torch.equal(params[k], b) for k, b in before.items())
    assert any(not torch.equal(p, t) for p, t in zip(model.target.parameters(), target))

    # Acting, here on a single observation, leaves the batch statistics alone.
    norm = model.encoder[1].net[1]
    stats = norm.running_mean.clone()
    obs = data[:1, 0].select("image", "is_first")
    model.act(obs, model.get_initial_state(1))
    assert torch.equal(norm.running_mean, stats)
    model.update(data, initial)
    assert not torch.equal(norm.running_mean, stats)


class _OtherPrior(RSSMPriorV3):
    """Not TorchRL's own class, so the rollout takes its general path."""


class _OtherRSSM(DreamerV3):
    def build_rssm(self, config, embed_dim):
        prior, posterior = super().build_rssm(config, embed_dim)
        prior.__class__ = _OtherPrior
        return prior, posterior


def test_another_rssm_class_takes_the_general_rollout():
    data, initial = _batch()
    out = []
    for cls in (DreamerV3, _OtherRSSM):
        model = _model(cls=cls)
        torch.manual_seed(3)
        with torch.no_grad():
            out.append(model.observe(model._to_sample(data, initial)))
        model.update(data, initial)
        assert model.video_pred(data, initial).isfinite().all()
    for key in ("belief", "prior_logits"):   # the first step does not depend on a draw
        torch.testing.assert_close(out[0]["next", key][:, 0], out[1]["next", key][:, 0])


def test_the_compiled_step_does_not_scan():
    """With TorchRL's scan, the compiled step's imagined actions do not follow the policy."""
    stepper = _model()._learner.stepper
    assert stepper.rssm_scan_unroll is None


def test_actions_are_drawn_from_the_policy():
    actor, n = _model().actor, 20_000
    logits = torch.tensor([2.0, 0.0, -1.0, 1.0, -30.0])
    dist = actor[-1].distribution_class(logits=logits.expand(n, ACTIONS))
    torch.manual_seed(0)
    draws = dist.sample()
    assert draws.shape == (n, ACTIONS) and (draws.sum(-1) == 1).all()
    assert dist.sample((3,)).shape == (3, n, ACTIONS)
    torch.testing.assert_close(draws.float().mean(0), logits.softmax(-1), atol=0.02, rtol=0)


@pytest.mark.parametrize("scales", [{}, {"dyn_deter": 1.0, "typo": 1.0}])
def test_losses_and_loss_scales_must_match(scales):
    model = _model(cls=_DeterPrediction, loss_scales=scales)
    with pytest.raises(ValueError, match="loss_scales"):
        model.update(*_batch())


@pytest.mark.parametrize("experiment,algorithm", [
    ("dreamer/atari100k", "r2dreamer"), ("dreamer/atari100k", "dreamerpro"), ("dreamer/dmc", "dreamer"),
])
def test_smoke_training(experiment, algorithm):
    """DreamerV3 on Atari is in test_smoke.py."""
    if experiment == "dreamer/atari100k":
        pytest.importorskip("ale_py")
    from src.train import _train
    from tests.test_smoke import _dreamer_overrides

    overrides = [f"algorithm={algorithm}", *_dreamer_overrides()]
    assert isinstance(_train(load_experiment_cfg(experiment, overrides)), dict)
