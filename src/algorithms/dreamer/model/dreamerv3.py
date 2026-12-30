"""DreamerV3, assembled from TorchRL's own DreamerV3 components.

Follows TorchRL's recipe (``sota-implementations/dreamer_v3``, v0.15.0, MIT): RSSM,
heads, losses, optimiser, slow critic and the update step are the public TorchRL
classes. This file wires them together, adapts them to the interface that
``DreamerAlgorithm`` expects, and is the base class of every variant.

A variant is a subclass that overrides the hooks below (``r2dreamer.py`` is the
shortest example, ``dreamerpro.py`` uses all of them). The README's "Adding a
variant" section walks through one.

==========================  ==================================================
``build_encoder``           another encoder; its output size sizes the RSSM
``build_decoder``           another decoder
``build_rssm``              another prior and posterior
``build_extra``             the variant's own modules, as plain attributes
``representation_losses``   its losses, weighted by ``loss_scales.<name>``
``before_update``           EMA targets, schedules: anything outside the graph
``param_groups``            learning rates; ``module_lrs`` in the config covers most cases
==========================  ==================================================
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from tensordict import TensorDict
from tensordict.nn import (
    InteractionType,
    ProbabilisticTensorDictModule,
    ProbabilisticTensorDictSequential,
    TensorDictModule,
    TensorDictSequential,
)
from torch import nn
from torchrl.data import Composite, Unbounded
from torchrl.envs import ExplorationType, set_exploration_type
from torchrl.envs.model_based.dreamer import DreamerEnv
from torchrl.modules import (
    DreamerV3DiscreteActor,
    DreamerV3ImageDecoder,
    DreamerV3ImageEncoder,
    DreamerV3MLP,
    OneHotCategorical,
    RSSMPosteriorV3,
    RSSMPriorV3,
    RSSMRolloutV3,
    RSSMStateEstimatorV3,
    SymExpTwoHot,
    WorldModelWrapper,
)
from torchrl.modules.distributions.continuous import IndependentNormal
from torchrl.objectives import (
    DreamerV3ActorLoss,
    DreamerV3Loss,
    DreamerV3ModelLoss,
    DreamerV3ValueLoss,
    SoftUpdate,
    ValueEstimators,
    symexp,
    symlog,
)
from torchrl.trainers.algorithms import DreamerV3OptimizationStepper, DreamerV3Optimizer

from src.algorithms.dreamer.networks import ConvDecoder, ConvEncoder

#: ``loss_scales`` entries of DreamerV3 itself; every other one belongs to a variant.
BASE_LOSSES = ("recon", "rew", "con", "dyn", "rep", "policy", "value", "repval")


def _float(x: torch.Tensor) -> torch.Tensor:
    return x.float()


def _detach(*xs: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tuple(x.detach() for x in xs)


def _cast_float(key) -> TensorDictModule:
    """Heads leave autocast in f32, as in the recipe."""
    return TensorDictModule(_float, in_keys=[key], out_keys=[key])


class _VectorEncoder(nn.Module):
    def __init__(self, size, cfg):
        super().__init__()
        self.net = DreamerV3MLP(size, None, depth=int(cfg.layers), num_cells=int(cfg.units))

    def forward(self, obs):
        return self.net(symlog(obs))


class _VectorDecoder(nn.Module):
    """Predicts in symlog space, where the loss compares, and maps back."""

    def __init__(self, feat_dim, size, cfg):
        super().__init__()
        self.net = DreamerV3MLP(feat_dim, size, depth=int(cfg.layers), num_cells=int(cfg.units))

    def forward(self, state, belief):
        return symexp(self.net(state, belief).float())


class _OneHotAction(OneHotCategorical):
    """TorchRL's action distribution with a `sample` that torch.compile can trace.

    The original splits the compiled step at every imagined action, and DreamerPro's
    backward pass then fails.
    """

    def sample(self, sample_shape=None):
        probs = self.probs.float()
        shape = (*(sample_shape or ()), *probs.shape[:-1], 1)
        index = (torch.rand(shape, device=probs.device) > probs.cumsum(-1)).sum(-1)
        return F.one_hot(index.clamp_max(probs.shape[-1] - 1), probs.shape[-1])


class _GaussianActor(nn.Module):
    """The recipe's ``_DreamerV3Actor``; TorchRL only ships the discrete actor."""

    def __init__(self, in_features, action_dim, layers, units, min_std, max_std, outscale):
        super().__init__()
        self.net = DreamerV3MLP(in_features, None, depth=layers, num_cells=units)
        # Two layers, not one split in half: AGC clips each parameter by its own norm.
        self.mean, self.std = (
            DreamerV3MLP(units, action_dim, depth=0, outscale=outscale) for _ in range(2)
        )
        self.min_std, self.max_std = min_std, max_std

    def forward(self, state, belief):
        hidden = self.net(belief, state)
        mean, std = self.mean(hidden), self.std(hidden)
        std = (self.max_std - self.min_std) * torch.sigmoid(std + 2) + self.min_std
        return mean.tanh().float(), std.float()


class _ModelLoss(DreamerV3ModelLoss):
    """TorchRL's world-model loss plus the ``representation_losses`` of a variant.

    TorchRL's stepper sums every ``loss_*`` entry, so adding entries is enough.
    """

    def __init__(self, world_model, variant_losses, scales, **kwargs):
        super().__init__(world_model, **kwargs)
        self.variant_losses, self.scales = variant_losses, scales

    def forward(self, sample):
        out, post = super().forward(sample)
        losses, metrics = self.variant_losses(post)
        active = {k for k, v in self.scales.items() if v and k not in BASE_LOSSES}
        if set(losses) != active:
            raise ValueError(
                f"Losses {sorted(losses)} do not match the non-zero variant "
                f"loss_scales {sorted(active)}."
            )
        for name, loss in losses.items():
            out.set(f"loss_variant_{name}", self.scales[name] * loss)
            out.set(f"variant/loss/{name}", loss.detach())
        for name, value in metrics.items():
            out.set(f"variant/{name}", value.detach())
        return out, post


def _select_key(pattern: str, shapes: dict, ndim: int) -> str | None:
    keys = [k for k, s in shapes.items() if len(s) == ndim and re.match(pattern, k)]
    if len(keys) > 1:
        raise NotImplementedError(f"One observation key per modality, got {keys}.")
    return keys[0] if keys else None


class DreamerV3(nn.Module):
    """TorchRL's DreamerV3 learner and policy behind the ``DreamerAlgorithm`` interface.

    Submodules, for variants and for reading checkpoints (``state``: flat one-hot
    z_t, ``belief``: h_t):

    ================  ===============================================================
    ``encoder``       ``obs -> embedding`` of size ``embed_dim``
    ``decoder``       ``(state, belief) -> obs``; ``None`` when ``loss_scales.recon`` is 0
    ``prior``         ``(state, belief, action) -> (logits, next state, next belief)``
    ``posterior``     ``(belief, embedding) -> (logits, state)``
    ``reward_head``   ``(belief, state) -> two-hot logits``
    ``cont_head``     ``(belief, state) -> logit``
    ``critic``        ``(belief, state) -> two-hot logits``; ``slow_critic`` holds its EMA
    ``actor``         TensorDict module, ``state, belief -> action``
    ================  ===============================================================
    """

    def __init__(self, config, obs_space, act_space):
        super().__init__()
        self.scales = {k: float(v) for k, v in config.loss_scales.items()}
        if self.scales["policy"] != 1 or self.scales["value"] != 1:
            raise ValueError("TorchRL's DreamerV3 fixes the policy and value scales at 1.")
        amp = {False: "off"}.get(config.perf.amp, config.perf.amp)  # YAML reads a bare off as False
        if amp not in ("bf16", "off"):
            raise ValueError(f"perf.amp must be bf16 or 'off', got {amp!r}.")

        self.device = torch.device(config.device)
        self._mixed_precision = amp == "bf16" and self.device.type == "cuda"
        self._horizon = int(config.horizon)
        rssm = config.rssm
        self._stoch, self._classes = int(rssm.stoch), int(rssm.discrete)
        self.state_dim, self.belief_dim = self._stoch * self._classes, int(rssm.deter)
        self.feat_dim = self.state_dim + self.belief_dim

        spaces = obs_space.spaces if hasattr(obs_space, "spaces") else obs_space
        shapes = {k: tuple(v.shape) for k, v in spaces.items()}
        image = _select_key(config.encoder.cnn_keys, shapes, 3)
        vector = _select_key(config.encoder.mlp_keys, shapes, 1)
        if (image is None) == (vector is None):
            raise NotImplementedError(
                f"Exactly one image or one vector observation, got {image}, {vector}."
            )
        self.obs_key, self.is_image = image or vector, image is not None

        self._discrete = hasattr(act_space, "n")
        self.act_dim = int(act_space.n) if self._discrete else int(sum(act_space.shape))

        with torch.device(self.device):
            self._build_modules(config, shapes[self.obs_key])
            self._build_learner(config, act_space)
        n = sum(p.numel() for g in self.optimizer.param_groups for p in g["params"])
        print(f"Optimizer has: {n} parameters.", flush=True)

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = bool(config.perf.cudnn_benchmark)
            if config.perf.tf32:
                torch.set_float32_matmul_precision("high")

    # ------------------------------------------------------------------
    # Hooks for variants
    # ------------------------------------------------------------------

    def build_encoder(self, config, obs_shape) -> tuple[nn.Module, int]:
        """The encoder, ``obs -> (..., embed_dim)``, and ``embed_dim``."""
        if not self.is_image:
            return _VectorEncoder(obs_shape[0], config.encoder.mlp), int(config.encoder.mlp.units)
        cfg, kind = config.encoder.cnn, str(config.image_networks)
        if kind == "torchrl":
            encoder = DreamerV3ImageEncoder(
                obs_shape[0], int(cfg.depth), tuple(cfg.mults), int(cfg.kernel_size)
            )
            return encoder, encoder.output_features(obs_shape)
        if kind == "official":
            encoder = ConvEncoder(cfg, obs_shape)
            return encoder, encoder.out_dim
        raise ValueError(f"image_networks must be 'torchrl' or 'official', got {kind!r}.")

    def build_decoder(self, config, obs_shape) -> nn.Module:
        """The decoder, ``(state, belief) -> obs``. Only called when ``recon > 0``."""
        if not self.is_image:
            return _VectorDecoder(self.feat_dim, obs_shape[0], config.decoder.mlp)
        cfg = config.decoder.cnn
        if config.image_networks == "official":
            return ConvDecoder(cfg, self.belief_dim, self.state_dim, obs_shape)
        return DreamerV3ImageDecoder(
            self.feat_dim, obs_shape, int(cfg.depth), tuple(cfg.mults),
            int(cfg.kernel_size), int(cfg.bspace),
        )

    def build_rssm(self, config, embed_dim) -> tuple[RSSMPriorV3, RSSMPosteriorV3]:
        """Prior and posterior, which share the layout of state and belief."""
        rssm = config.rssm
        sizes = dict(
            hidden_dim=int(rssm.hidden), rnn_hidden_dim=self.belief_dim,
            num_categoricals=self._stoch, num_classes=self._classes,
            unimix=float(rssm.unimix_ratio),
        )
        prior = RSSMPriorV3(
            action_shape=torch.Size([self.act_dim]), action_dim=self.act_dim,
            recurrent_model="block_gru", num_blocks=int(rssm.blocks),
            num_layers=int(rssm.dyn_layers), prior_num_layers=int(rssm.img_layers), **sizes,
        )
        posterior = RSSMPosteriorV3(
            obs_embed_dim=embed_dim, use_rms_norm=True, num_layers=int(rssm.obs_layers), **sizes
        )
        return prior, posterior

    def build_extra(self, config) -> None:
        """Create the variant's modules as attributes, e.g. ``self.projector = ...``.

        Runs after every submodule above exists. What requires a gradient is
        optimised, everything is checkpointed.
        """

    def representation_losses(self, post) -> tuple[dict, dict]:
        """The variant's scalar losses, unweighted, and scalar metrics to log.

        Each loss needs a non-zero ``loss_scales`` entry of its name, and the other
        way round. Runs inside the compiled step, so no Python side effects.

        ``post`` is a ``(B, T)`` TensorDict of the posterior rollout, with gradients.
        Row t holds a_{t-1} as ``action`` and everything that followed it under
        ``next``: the observation (``self.obs_key``), ``true_reward``, ``done``,
        ``terminated``, ``encoded_latents``, ``prior_logits``, ``posterior_logits``,
        ``state`` and ``belief``. ``is_init`` marks an episode's first row, where the
        action and the previous latent are zeroed. See also ``features`` and ``observe``.
        """
        return {}, {}

    def before_update(self, sample) -> None:
        """Runs eagerly before every gradient step: EMA targets, schedules.

        Change parameters and buffers in place; the compiled step keeps their addresses.
        """

    def param_groups(self, config) -> list[dict]:
        """Optimiser groups: one per ``module_lrs`` entry, and one for the rest."""
        groups, taken = [], set()
        for name, lr in (config.get("module_lrs") or {}).items():
            params = [p for p in self.get_submodule(name).parameters() if p.requires_grad]
            groups.append({"params": params, "lr": float(lr)})
            taken.update(map(id, params))
        rest = [p for p in self.parameters() if p.requires_grad and id(p) not in taken]
        return [{"params": rest}, *groups]

    # ------------------------------------------------------------------
    # Helpers for variants
    # ------------------------------------------------------------------

    def features(self, post) -> torch.Tensor:
        """What the heads and the actor read: ``[belief, state]`` of the posterior."""
        return torch.cat([post["next", "belief"], post["next", "state"]], -1)

    def observe(self, sample):
        """Encode a sample and roll the posterior over it, e.g. for an augmented view.

        Needs the keys of ``_to_sample``; returns the ``post`` of ``representation_losses``.
        """
        return self._learner.observe(sample)

    @torch.no_grad()
    def slow_value(self, belief, state) -> torch.Tensor:
        """The slow critic's value of any latent, e.g. as a target on predicted ones."""
        td = TensorDict({"belief": belief, "state": state}, belief.shape[:-1])
        value = self._learner.value
        with self.slow_critic.to_module(value, preserve_module_state=False):
            return value(td)["state_value"]

    # ------------------------------------------------------------------
    # Assembly (TorchRL recipe: build_world_model ... _build_learner)
    # ------------------------------------------------------------------

    def _build_modules(self, config, obs_shape):
        self.encoder, self.embed_dim = self.build_encoder(config, obs_shape)
        self.decoder = self.build_decoder(config, obs_shape) if self.scales["recon"] else None
        self.prior, self.posterior = self.build_rssm(config, self.embed_dim)

        # Every head reads belief before state.
        def head(cfg, out):
            return DreamerV3MLP(
                self.feat_dim, out, depth=int(cfg.layers), num_cells=int(cfg.units),
                outscale=float(cfg.outscale),
            )

        self.reward_head = head(config.reward, int(config.reward.bins))
        self.cont_head = head(config.cont, 1)
        self.critic = head(config.critic, int(config.critic.bins))
        a = config.actor
        if self._discrete:
            self.actor = DreamerV3DiscreteActor(
                self.feat_dim, self.act_dim, depth=int(a.layers), num_cells=int(a.units),
                unimix=float(a.unimix_ratio),
            )
            self.actor[-1].distribution_class = _OneHotAction
        else:
            net = _GaussianActor(
                self.feat_dim, self.act_dim, int(a.layers), int(a.units),
                float(a.min_std), float(a.max_std), float(a.outscale),
            )
            self.actor = ProbabilisticTensorDictSequential(
                TensorDictModule(net, ["state", "belief"], ["loc", "scale"]),
                ProbabilisticTensorDictModule(
                    ["loc", "scale"], ["action"], distribution_class=IndependentNormal,
                    default_interaction_type=InteractionType.RANDOM,
                    return_log_prob=True, log_prob_key="action_log_prob",
                ),
            )
        self.build_extra(config)

    def _build_learner(self, config, act_space):
        scales = self.scales
        reward_bins, value_bins = int(config.reward.bins), int(config.critic.bins)
        root, nxt = ["belief", "state"], [("next", "belief"), ("next", "state")]

        # World model.
        observe = TensorDictSequential(
            TensorDictModule(
                self.encoder, [("next", self.obs_key)], [("next", "encoded_latents")]
            ),
            RSSMRolloutV3(
                TensorDictModule(
                    self.prior, ["state", "belief", "action"],
                    [("next", "prior_logits"), ("next", "state"), ("next", "belief")],
                ),
                TensorDictModule(
                    self.posterior, [("next", "belief"), ("next", "encoded_latents")],
                    [("next", "posterior_logits"), ("next", "state")],
                ),
                reset_key="is_init",
            ),
        )
        decode, latents = [], [("next", "state"), ("next", "belief")]
        if self.decoder is not None:
            if config.decoder.detach:
                probe = [("next", "probe_state"), ("next", "probe_belief")]
                decode.append(TensorDictModule(_detach, latents, probe))
                latents = probe
            decode += [
                TensorDictModule(self.decoder, latents, [("next", "reconstruction")]),
                _cast_float(("next", "reconstruction")),
            ]
        reward_decode = SymExpTwoHot(reward_bins)
        world_model = TensorDictSequential(
            observe, *decode,
            TensorDictModule(self.reward_head, nxt, [("next", "reward_logits")]),
            _cast_float(("next", "reward_logits")),
            TensorDictModule(reward_decode, [("next", "reward_logits")], [("next", "reward")]),
            TensorDictModule(self.cont_head, nxt, [("next", "continue_pred")]),
            _cast_float(("next", "continue_pred")),
        )
        continuation = TensorDictSequential(
            TensorDictModule(self.cont_head, root, ["continue_logits"]),
            _cast_float("continue_logits"),
            TensorDictModule(nn.Sigmoid(), ["continue_logits"], ["continuation"]),
        )
        value = TensorDictSequential(
            TensorDictModule(self.critic, root, ["state_value_logits"]),
            _cast_float("state_value_logits"),
            TensorDictModule(SymExpTwoHot(value_bins), ["state_value_logits"], ["state_value"]),
        )

        # Imagination environment, sharing the prior and the reward head.
        imagination = DreamerEnv(
            WorldModelWrapper(
                TensorDictModule(self.prior, ["state", "belief", "action"], ["_", "state", "belief"]),
                TensorDictSequential(
                    TensorDictModule(self.reward_head, root, ["reward_logits"]),
                    _cast_float("reward_logits"),
                    TensorDictModule(reward_decode, ["reward_logits"], ["reward"]),
                ),
            ),
            prior_shape=(self.state_dim,), belief_shape=(self.belief_dim,), device=self.device,
        )
        imagination.observation_spec = Composite(
            state=Unbounded(self.state_dim), belief=Unbounded(self.belief_dim), device=self.device
        )
        imagination.state_spec = imagination.observation_spec.clone()
        imagination.action_spec = act_space.to(self.device)
        imagination.reward_spec = Unbounded((1,), device=self.device)

        # Losses, with the settings the recipe passes explicitly.
        model_loss = _ModelLoss(
            world_model, self.representation_losses, scales,
            lambda_reco=scales["recon"], lambda_reward=scales["rew"], lambda_continue=scales["con"],
            lambda_dynamic=scales["dyn"], lambda_representation=scales["rep"], kl_mode="separate",
            unimix=float(config.rssm.unimix_ratio), free_bits=float(config.kl_free),
            num_reward_bins=reward_bins, reco_symlog=not self.is_image,
            continue_target_scale=1 - 1 / self._horizon, global_average=False, detach_output=False,
        )
        # TorchRL's loss always compares two keys. Without a decoder it gets the
        # observation twice: a zero with no gradient.
        model_loss.set_keys(
            pixels=self.obs_key, reco_pixels="reconstruction" if decode else self.obs_key
        )
        actor_loss = DreamerV3ActorLoss(
            self.actor, value, imagination, continuation_model=continuation,
            imagination_horizon=int(config.imag_horizon), entropy_bonus=float(config.act_entropy),
            use_reinforce=True,
        )
        # The continuation target already carries the discount (official `contdisc`).
        actor_loss.make_value_estimator(
            ValueEstimators.TDLambda, gamma=1.0, lmbda=float(config.lamb)
        )
        value_loss = DreamerV3ValueLoss(
            value, value_loss="two_hot", num_value_bins=value_bins, actor_loss=actor_loss,
            slow_critic_regularization=1.0,
        )
        loss = DreamerV3Loss(
            model_loss, actor_loss, value_loss, replay_value_loss_weight=scales["repval"],
            continuation_horizon=float(self._horizon), lmbda=float(config.lamb),
        )
        # The rest of the learner's state; the networks are attributes already.
        self.slow_critic = value_loss.target_value_model_params
        self.return_norm = actor_loss.retnorm
        loss.to(self.device)
        super().to(self.device)

        self.optimizer = DreamerV3Optimizer(
            self.param_groups(config),
            lr=float(config.lr), agc=float(config.agc), parameter_norm_min=float(config.pmin),
            beta1=float(config.beta1), beta2=float(config.beta2), eps=float(config.eps),
            warmup_steps=int(config.warmup),
        )
        compiled = bool(config.compile) and self.device.type == "cuda"
        stepper = DreamerV3OptimizationStepper(
            loss, self.optimizer, SoftUpdate(value_loss, tau=float(config.slow_target_fraction)),
            compile_train_step=compiled, cudagraph=compiled,
            compile_mode=config.compile if isinstance(config.compile, str) else "default",
            mixed_precision=self._mixed_precision,
            # No RSSM scan. Compiled together with it, imagined actions are not drawn
            # from the policy (scripts/lena_dreamer/compiled_sampling.py), and its loop
            # counter needs a C++ compiler on the node.
            rssm_scan_unroll=None,
        )
        policy = TensorDictSequential(
            TensorDictModule(self.encoder, [self.obs_key], ["encoded_latents"]),
            RSSMStateEstimatorV3(self.prior, self.posterior),
            self.actor,
        )
        # In a namespace, not as submodules: they only hold the modules above again.
        self._learner = SimpleNamespace(
            loss=loss, stepper=stepper, observe=observe, value=value, policy=policy,
            needs_warmup=compiled,
        )

    def to(self, *args, **kwargs):
        """Built on its device: moving would detach the optimiser and compiled step."""
        device = torch._C._nn._parse_to(*args, **kwargs)[0]
        resolve = lambda d: torch.empty(0, device=d).device  # noqa: E731  cuda -> cuda:0
        if device is not None and resolve(device) != resolve(self.device):
            raise ValueError(f"Built on {self.device}; set dreamer_config.device instead.")
        return self

    # ------------------------------------------------------------------
    # Acting
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_initial_state(self, B):
        zeros = lambda n: torch.zeros(B, n, device=self.device)  # noqa: E731
        return TensorDict(
            {"stoch": zeros(self.state_dim), "deter": zeros(self.belief_dim),
             "prev_action": zeros(self.act_dim)},
            batch_size=(B,),
        )

    @torch.no_grad()
    def act(self, obs, state, eval=False):
        """One policy step on ``(B,)`` observations; returns the action and next state.

        Acting uses eval mode and ``update`` train mode, for a variant's batch norm.
        """
        self.eval()
        td = TensorDict(
            {
                self.obs_key: obs[self.obs_key].float(),
                "is_init": obs["is_first"].bool(),
                "state": state["stoch"].float(),
                "belief": state["deter"].float(),
                "previous_action": state["prev_action"].float(),
            },
            batch_size=state.batch_size,
        )
        mode = ExplorationType.DETERMINISTIC if eval else ExplorationType.RANDOM
        with set_exploration_type(mode), self._autocast():
            td = self._learner.policy(td)
        action = td["action"].float()
        return action, TensorDict(
            {"stoch": td["state"], "deter": td["belief"], "prev_action": action},
            batch_size=state.batch_size,
        )

    def _autocast(self):
        return torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self._mixed_precision
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _to_sample(self, data, initial):
        """Replay rows -> TorchRL transitions.

        Row t holds o_t, what arrived with it, and a_{t-1}. In TorchRL's layout
        o_t is the ``next`` observation of the transition that took a_{t-1}. On an
        episode's first row the rollout zeroes state, belief and action, so the
        reset observation is trained on, as in the official code.
        """
        B, T = data.shape
        flag = lambda key: data[key].bool().reshape(B, T, 1)  # noqa: E731
        stoch, deter = initial
        return TensorDict(
            {
                # The rollout reads the carry at t = 0 only.
                "state": stoch.reshape(B, 1, -1).expand(B, T, -1),
                "belief": deter.reshape(B, 1, -1).expand(B, T, -1),
                "action": data["action"].float(),
                "is_init": flag("is_first"),
                "next": {
                    self.obs_key: data[self.obs_key].float(),
                    "reward": data["reward"].float().reshape(B, T, 1),
                    "done": flag("is_last"),
                    "terminated": flag("is_terminal"),
                },
            },
            batch_size=(B, T),
        )

    def update(self, data, initial):
        """One gradient step. Returns the posterior latents for replay, and metrics."""
        self.train()
        sample = self._to_sample(data, initial)
        if self._learner.needs_warmup:
            self._warmup(sample)
        self.before_update(sample)
        out = self._learner.stepper.step(None, sample)
        context = sample["replay_context"]
        return (context["state"], context["belief"]), self._metrics(out)

    def _warmup(self, sample):
        print("Compiling the DreamerV3 learner step...", flush=True)
        # The stepper runs the losses without training; it restores the buffers of
        # TorchRL's modules, this also covers a variant's (batch norm statistics).
        buffers = [(b, b.clone()) for b in self.buffers()]
        self._learner.stepper.warmup(sample)
        with torch.no_grad():
            for buffer, saved in buffers:
                buffer.copy_(saved)
        self._learner.needs_warmup = False

    def _metrics(self, out):
        """Losses unweighted, under the names the runs before TorchRL 0.15 logged."""
        weighted = {
            self.obs_key: ("loss_model_reco", "recon"), "rew": ("loss_model_reward", "rew"),
            "con": ("loss_model_continue", "con"), "dyn": ("loss_model_dynamic", "dyn"),
            "rep": ("loss_model_representation", "rep"),
        }
        mets = {
            f"loss/{k}": out[key] / self.scales[s]
            for k, (key, s) in weighted.items() if self.scales[s]
        }
        mets["loss/policy"], mets["loss/value"] = out["loss_actor"], out["loss_value"]
        mets["loss/repval"] = out["replay_value"]
        mets.update({k.removeprefix("variant/"): v for k, v in out.items() if k.startswith("variant/")})
        mets["opt/loss"] = sum(v for k, v in out.items() if k.startswith("loss_"))
        mets["action_entropy"] = out["actor_entropy"]
        mets["ret_005"], mets["ret_095"] = out["return_low"], out["return_high"]
        mets["con"] = out["continuation_mean"]
        group = self.optimizer.param_groups[0]
        warmup = group["warmup_steps"]
        mets["opt/lr"] = group["lr"] * (min(1.0, (group["step"] - 1) / warmup) if warmup else 1.0)
        return mets

    # ------------------------------------------------------------------
    # Checkpointing: networks, slow critic and return scale are in state_dict()
    # ------------------------------------------------------------------

    def optim_state_dict(self):
        return self._learner.stepper.state_dict()

    def load_optim_state_dict(self, state):
        self._learner.stepper.load_state_dict(state)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    @property
    def renders_video(self) -> bool:
        """Whether ``video_pred`` works: there is a decoder and it draws images."""
        return self.is_image and self.decoder is not None

    @torch.no_grad()
    def video_pred(self, data, initial, context=5):
        """``(B, T, C, 3H, W)`` tile: truth / reconstruction then open loop / error."""
        self.eval()
        B = min(data.shape[0], 6)
        sample = self._to_sample(data[:B], tuple(x[:B] for x in initial))
        with self._autocast():
            post = self.observe(sample[:, :context])["next"]
            states, beliefs = [post["state"]], [post["belief"]]
            state, belief = post["state"][:, -1], post["belief"][:, -1]
            for t in range(context, data.shape[1]):
                _, state, belief = self.prior(state, belief, sample["action"][:, t])
                states.append(state[:, None])
                beliefs.append(belief[:, None])
            model = self.decoder(torch.cat(states, 1), torch.cat(beliefs, 1)).float()
        truth = sample["next", self.obs_key]
        return torch.cat([truth, model, (model - truth + 1.0) / 2.0], 3)
