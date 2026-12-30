"""DreamerV3 assembled from TorchRL's own DreamerV3 components.

Follows TorchRL's recipe (``sota-implementations/dreamer_v3``, v0.15.0, MIT): RSSM,
heads, losses, optimiser, slow critic and the update step are the public TorchRL
classes. This file only wires them together and adapts them to the interface that
``DreamerAlgorithm`` expects, so environments, replay, evaluation and logging are
shared with the hand-written port in ``dreamerv3.py``.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import torch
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

import src.algorithms.dreamer.networks as networks
import src.algorithms.dreamer.perf_flags as perf_flags
from src.algorithms.dreamer.tools import weight_init_


def _float(x: torch.Tensor) -> torch.Tensor:
    return x.float()


def _cast_float(key) -> TensorDictModule:
    """Heads leave autocast in f32, as in the recipe."""
    return TensorDictModule(_float, in_keys=[key], out_keys=[key])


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


def _select_key(pattern: str, shapes: dict, ndim: int) -> str | None:
    keys = [k for k, s in shapes.items() if len(s) == ndim and re.match(pattern, k)]
    if len(keys) > 1:
        raise NotImplementedError(f"One observation key per modality, got {keys}.")
    return keys[0] if keys else None


class DreamerV3TorchRL(nn.Module):
    """TorchRL's DreamerV3 learner and policy behind the ``DreamerAlgorithm`` interface.

    Reads the same ``dreamer_config`` as the hand-written port. Two options are its own:

    image_networks
        ``torchrl``: TorchRL's encoder and decoder (strided convolutions).
        ``official``: the networks of the official Atari config (max-pooling and
        nearest-neighbour upsampling), taken from the hand-written port.
    compile
        ``true`` or a ``torch.compile`` mode: TorchRL's fast path on CUDA, i.e. the
        whole learner step compiled around an RSSM scan and captured in a CUDA graph.
        ``false``: eager.
    """

    def __init__(self, config, obs_space, act_space):
        super().__init__()
        perf = perf_flags.configure(config.get("perf", None))
        if perf.amp == "fp16":
            raise ValueError("TorchRL's DreamerV3 supports perf.amp=bf16 or 'off'.")
        scales = dict(config.loss_scales)
        if scales["policy"] != 1 or scales["value"] != 1:
            raise ValueError("TorchRL's DreamerV3 fixes the policy and value scales at 1.")
        if int(config.slow_target_update) != 1:
            raise ValueError("TorchRL's DreamerV3 updates the slow critic every step.")

        self.device = torch.device(config.device)
        self._scales = scales
        self._mixed_precision = perf.amp == "bf16" and self.device.type == "cuda"
        self._horizon = int(config.horizon)
        rssm = config.rssm
        self._stoch, self._classes = int(rssm.stoch), int(rssm.discrete)
        self._state_dim, self._deter = self._stoch * self._classes, int(rssm.deter)

        spaces = obs_space.spaces if hasattr(obs_space, "spaces") else obs_space
        shapes = {k: tuple(v.shape) for k, v in spaces.items()}
        image = _select_key(config.encoder.cnn_keys, shapes, 3)
        vector = _select_key(config.encoder.mlp_keys, shapes, 1)
        if (image is None) == (vector is None):
            raise NotImplementedError(
                f"Exactly one image or one vector observation, got {image}, {vector}."
            )
        self._obs_key, self._is_image = image or vector, image is not None
        # DreamerAlgorithm reads this to decide whether to log world-model videos.
        self.decoder = SimpleNamespace(cnn_shapes={image: shapes[image]} if image else {})

        self._discrete = hasattr(act_space, "n")
        self.act_dim = int(act_space.n) if self._discrete else int(sum(act_space.shape))

        with torch.device(self.device):
            self._build(config, shapes[self._obs_key], act_space)
        n = sum(p.numel() for g in self.optimizer.param_groups for p in g["params"] if p.requires_grad)
        print(f"Optimizer has: {n} parameters.", flush=True)

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = perf.cudnn_benchmark
            if perf.tf32:
                torch.set_float32_matmul_precision("high")

    # ------------------------------------------------------------------
    # Assembly (TorchRL recipe: build_world_model ... _build_learner)
    # ------------------------------------------------------------------

    def _image_networks(self, config, shape):
        """Encoder, its output size, and decoder for ``(C, H, W)`` images."""
        enc, dec = config.encoder.cnn, config.decoder.cnn
        kind = str(config.image_networks)
        if kind == "torchrl":
            encoder = DreamerV3ImageEncoder(
                shape[0], int(enc.depth), tuple(enc.mults), int(enc.kernel_size)
            )
            decoder = DreamerV3ImageDecoder(
                self._state_dim + self._deter, shape, int(dec.depth), tuple(dec.mults),
                int(dec.kernel_size), int(dec.bspace),
            )
            return encoder, encoder.output_features(shape), decoder
        if kind == "official":
            encoder = networks.ConvEncoder(enc, (*shape[1:], shape[0]))
            encoder.apply(weight_init_)
            decoder = networks.ConvDecoder(dec, self._deter, self._state_dim, shape)
            return encoder, encoder.out_dim, decoder
        raise ValueError(f"image_networks must be 'torchrl' or 'official', got {kind!r}.")

    def _build(self, config, obs_shape, act_space):
        feat_dim, rssm = self._state_dim + self._deter, config.rssm
        obs_key = ("next", self._obs_key)

        # Encoder and decoder.
        if self._is_image:
            encoder, embed_dim, decoder = self._image_networks(config, obs_shape)
            encode = [TensorDictModule(encoder, [obs_key], [("next", "encoded_latents")])]
            decode = [
                TensorDictModule(
                    decoder, [("next", "state"), ("next", "belief")], [("next", "reco_pixels")]
                ),
                _cast_float(("next", "reco_pixels")),
            ]
        else:
            enc, dec = config.encoder.mlp, config.decoder.mlp
            embed_dim = int(enc.units)
            encoder = DreamerV3MLP(obs_shape[0], None, depth=int(enc.layers), num_cells=embed_dim)
            decoder = DreamerV3MLP(
                feat_dim, obs_shape[0], depth=int(dec.layers), num_cells=int(dec.units)
            )
            encode = [
                TensorDictModule(symlog, [obs_key], [("next", "symlog_observation")]),
                TensorDictModule(
                    encoder, [("next", "symlog_observation")], [("next", "encoded_latents")]
                ),
            ]
            # The loss compares in symlog space, so the prediction is mapped back.
            decode = [
                TensorDictModule(
                    decoder, [("next", "state"), ("next", "belief")], [("next", "reco_pixels")]
                ),
                _cast_float(("next", "reco_pixels")),
                TensorDictModule(symexp, [("next", "reco_pixels")], [("next", "reco_pixels")]),
            ]

        # RSSM.
        unimix = float(rssm.unimix_ratio)
        sizes = dict(
            hidden_dim=int(rssm.hidden), rnn_hidden_dim=self._deter,
            num_categoricals=self._stoch, num_classes=self._classes, unimix=unimix,
        )
        prior = RSSMPriorV3(
            action_shape=torch.Size([self.act_dim]), action_dim=self.act_dim,
            recurrent_model="block_gru", num_blocks=int(rssm.blocks),
            num_layers=int(rssm.dyn_layers), prior_num_layers=int(rssm.img_layers), **sizes,
        )
        posterior = RSSMPosteriorV3(
            obs_embed_dim=embed_dim, use_rms_norm=True, num_layers=int(rssm.obs_layers), **sizes
        )
        rollout = RSSMRolloutV3(
            TensorDictModule(
                prior, ["state", "belief", "action"],
                [("next", "prior_logits"), ("next", "state"), ("next", "belief")],
            ),
            TensorDictModule(
                posterior, [("next", "belief"), ("next", "encoded_latents")],
                [("next", "posterior_logits"), ("next", "state")],
            ),
            reset_key="is_init",
        )

        # Heads. Every head reads belief before state.
        def head(cfg, out):
            return DreamerV3MLP(
                feat_dim, out, depth=int(cfg.layers), num_cells=int(cfg.units),
                outscale=float(cfg.outscale),
            )

        reward_bins, value_bins = int(config.reward.shape[0]), int(config.critic.shape[0])
        reward, cont = head(config.reward, reward_bins), head(config.cont, 1)
        reward_decode = SymExpTwoHot(reward_bins)
        root, nxt = ["belief", "state"], [("next", "belief"), ("next", "state")]
        world_model = TensorDictSequential(
            TensorDictSequential(*encode), rollout, TensorDictSequential(*decode),
            TensorDictModule(reward, nxt, [("next", "reward_logits")]),
            _cast_float(("next", "reward_logits")),
            TensorDictModule(reward_decode, [("next", "reward_logits")], [("next", "reward")]),
            TensorDictModule(cont, nxt, [("next", "continue_pred")]),
            _cast_float(("next", "continue_pred")),
        )
        continuation = TensorDictSequential(
            TensorDictModule(cont, root, ["continue_logits"]),
            _cast_float("continue_logits"),
            TensorDictModule(nn.Sigmoid(), ["continue_logits"], ["continuation"]),
        )

        a = config.actor
        if self._discrete:
            actor = DreamerV3DiscreteActor(
                feat_dim, self.act_dim, depth=int(a.layers), num_cells=int(a.units),
                unimix=float(a.dist.disc.unimix_ratio),
            )
        else:
            actor = ProbabilisticTensorDictSequential(
                TensorDictModule(
                    _GaussianActor(
                        feat_dim, self.act_dim, int(a.layers), int(a.units),
                        float(a.dist.cont.min_std), float(a.dist.cont.max_std), float(a.outscale),
                    ),
                    ["state", "belief"], ["loc", "scale"],
                ),
                ProbabilisticTensorDictModule(
                    ["loc", "scale"], ["action"], distribution_class=IndependentNormal,
                    default_interaction_type=InteractionType.RANDOM,
                    return_log_prob=True, log_prob_key="action_log_prob",
                ),
            )
        value = TensorDictSequential(
            TensorDictModule(head(config.critic, value_bins), root, ["state_value_logits"]),
            _cast_float("state_value_logits"),
            TensorDictModule(SymExpTwoHot(value_bins), ["state_value_logits"], ["state_value"]),
        )

        # Imagination environment, sharing the prior and the reward head.
        imagination = DreamerEnv(
            WorldModelWrapper(
                TensorDictModule(prior, ["state", "belief", "action"], ["_", "state", "belief"]),
                TensorDictSequential(
                    TensorDictModule(reward, root, ["reward_logits"]),
                    _cast_float("reward_logits"),
                    TensorDictModule(reward_decode, ["reward_logits"], ["reward"]),
                ),
            ),
            prior_shape=(self._state_dim,), belief_shape=(self._deter,), device=self.device,
        )
        imagination.observation_spec = Composite(
            state=Unbounded(self._state_dim), belief=Unbounded(self._deter), device=self.device
        )
        imagination.state_spec = imagination.observation_spec.clone()
        imagination.action_spec = act_space.to(self.device)
        imagination.reward_spec = Unbounded((1,), device=self.device)

        # Losses, with the settings the recipe passes explicitly.
        s = self._scales
        model_loss = DreamerV3ModelLoss(
            world_model, lambda_reco=s["recon"], lambda_reward=s["rew"], lambda_continue=s["con"],
            lambda_dynamic=s["dyn"], lambda_representation=s["rep"], kl_mode="separate",
            unimix=unimix, free_bits=float(config.kl_free), num_reward_bins=reward_bins,
            reco_symlog=not self._is_image, continue_target_scale=1 - 1 / self._horizon,
            global_average=False, detach_output=False,
        )
        model_loss.set_keys(pixels=self._obs_key, reco_pixels="reco_pixels")
        actor_loss = DreamerV3ActorLoss(
            actor, value, imagination, continuation_model=continuation,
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
        self.loss_module = DreamerV3Loss(
            model_loss, actor_loss, value_loss, replay_value_loss_weight=s["repval"],
            continuation_horizon=float(self._horizon), lmbda=float(config.lamb),
        )
        self.loss_module.to(self.device)

        self.optimizer = DreamerV3Optimizer(
            [*world_model.parameters(), *actor.parameters(), *value_loss.parameters()],
            lr=float(config.lr), agc=float(config.agc), parameter_norm_min=float(config.pmin),
            beta1=float(config.beta1), beta2=float(config.beta2), eps=float(config.eps),
            warmup_steps=int(config.warmup),
        )
        compiled = bool(config.compile) and self.device.type == "cuda"
        self.stepper = DreamerV3OptimizationStepper(
            self.loss_module, self.optimizer,
            SoftUpdate(value_loss, tau=float(config.slow_target_fraction)),
            compile_train_step=compiled, cudagraph=compiled,
            compile_mode=config.compile if isinstance(config.compile, str) else "default",
            mixed_precision=self._mixed_precision,
        )
        self._needs_warmup = compiled

        # Acting policy: shares the trained encoder, RSSM and actor.
        root_key = lambda key: key[1] if isinstance(key, tuple) else key  # noqa: E731
        self._policy = TensorDictSequential(
            *(
                TensorDictModule(m.module, [root_key(k) for k in m.in_keys],
                                 [root_key(k) for k in m.out_keys])
                for m in encode
            ),
            RSSMStateEstimatorV3(prior, posterior),
            actor,
        )
        self._parts = SimpleNamespace(
            encoder=encoder, prior=prior, posterior=posterior, decoder=decoder, reward=reward,
            cont=cont, actor=actor, value_loss=value_loss,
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
            {"stoch": zeros(self._state_dim), "deter": zeros(self._deter),
             "prev_action": zeros(self.act_dim)},
            batch_size=(B,),
        )

    @torch.no_grad()
    def act(self, obs, state, eval=False):
        """One policy step on ``(B,)`` observations; returns the action and next state."""
        td = TensorDict(
            {
                self._obs_key: obs[self._obs_key].float(),
                "is_init": obs["is_first"].bool(),
                "state": state["stoch"].float(),
                "belief": state["deter"].float(),
                "previous_action": state["prev_action"].float(),
            },
            batch_size=state.batch_size,
        )
        mode = ExplorationType.DETERMINISTIC if eval else ExplorationType.RANDOM
        with set_exploration_type(mode), self._autocast():
            td = self._policy(td)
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
                    self._obs_key: data[self._obs_key].float(),
                    "reward": data["reward"].float().reshape(B, T, 1),
                    "done": flag("is_last"),
                    "terminated": flag("is_terminal"),
                },
            },
            batch_size=(B, T),
        )

    def update(self, data, initial):
        sample = self._to_sample(data, initial)
        if self._needs_warmup:
            print("Compiling TorchRL's DreamerV3 learner step...", flush=True)
            self.stepper.warmup(sample)
            self._needs_warmup = False
        out = self.stepper.step(None, sample)
        context = sample["replay_context"]
        return (context["state"], context["belief"]), self._metrics(out)

    def _metrics(self, out):
        """TorchRL's metrics under the hand-written port's names, losses unweighted."""
        weighted = {
            self._obs_key: ("loss_model_reco", "recon"), "rew": ("loss_model_reward", "rew"),
            "con": ("loss_model_continue", "con"), "dyn": ("loss_model_dynamic", "dyn"),
            "rep": ("loss_model_representation", "rep"),
        }
        mets = {f"loss/{k}": out[key] / self._scales[s] for k, (key, s) in weighted.items()}
        mets["loss/policy"], mets["loss/value"] = out["loss_actor"], out["loss_value"]
        mets["loss/repval"] = out["replay_value"]
        mets["opt/loss"] = sum(v for k, v in out.items() if k.startswith("loss_"))
        mets["action_entropy"] = out["actor_entropy"]
        mets["ret_005"], mets["ret_095"] = out["return_low"], out["return_high"]
        mets["con"] = out["continuation_mean"]
        group = self.optimizer.param_groups[0]
        warmup = group["warmup_steps"]
        mets["opt/lr"] = group["lr"] * (min(1.0, (group["step"] - 1) / warmup) if warmup else 1.0)
        return mets

    # ------------------------------------------------------------------
    # Checkpointing: the parameters are in state_dict()
    # ------------------------------------------------------------------

    def optim_state_dict(self):
        return self.stepper.state_dict()

    def load_optim_state_dict(self, state):
        self.stepper.load_state_dict(state)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    @torch.no_grad()
    def video_pred(self, data, initial, context=5):
        """``(B, T, C, 3H, W)`` tile: truth / reconstruction then open loop / error."""
        B = min(data.shape[0], 6)
        sample = self._to_sample(data[:B], tuple(x[:B] for x in initial))
        parts = self._parts
        encode, rollout = self.loss_module.model_loss.world_model[:2]
        with self._autocast():
            post = rollout._forward_fast(encode(sample[:, :context]))["next"]
            states, beliefs = [post["state"]], [post["belief"]]
            state, belief = post["state"][:, -1], post["belief"][:, -1]
            for t in range(context, data.shape[1]):
                _, state, belief = parts.prior(state, belief, sample["action"][:, t])
                states.append(state[:, None])
                beliefs.append(belief[:, None])
            model = parts.decoder(torch.cat(states, 1), torch.cat(beliefs, 1)).float()
        truth = sample["next", self._obs_key]
        return torch.cat([truth, model, (model - truth + 1.0) / 2.0], 3)
