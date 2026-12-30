"""Numeric parity of this port with the official JAX DreamerV3, on CPU.

Loads identical weights and an identical replay batch into both code bases,
replaces categorical sampling by the argmax in both (the straight-through
gradient is kept), and compares every loss, every parameter gradient, and the
parameters after several optimiser steps.

    git clone https://github.com/danijar/dreamerv3 OFFICIAL   # e01491f
    python scripts/lena_dreamer/official_parity.py OFFICIAL official.contdisc=false

Further KEY=VALUE pairs override the port's dreamer_config, or the official agent config
with the prefix `official.`. The official continuation head learns the discounted
target (contdisc), the port multiplies by the discount instead. With
`official.contdisc=false` everything else matches, up to a factor 1 - 1/333 on the
policy and value losses, which the official code only adds in that mode.

Needs torch, torchrl, omegaconf and the official requirements in one venv.
"""
import functools
import os
import pathlib
import sys

os.environ["JAX_PLATFORMS"] = "cpu"
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), sys.argv[1]]

import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import optax
import ruamel.yaml as yaml
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

import embodied.jax.nets as nn
import embodied.jax.outs as outs
from dreamerv3.agent import Agent
from src.algorithms.dreamer.model.dreamerv3 import DreamerV3

OVERRIDES = [a.split("=", 1) for a in sys.argv[2:]]
B, T, ACTIONS, STEPS = 3, 10, 6, 4
DETER, HIDDEN, STOCH, CLASSES, DEPTH, UNITS = 64, 16, 32, 8, 4, 16

nn.COMPUTE_DTYPE = jnp.float32
outs.Categorical.sample = lambda self, seed, shape=(): jnp.argmax(self.logits, -1)
torch.multinomial = lambda p, n, **kw: p.argmax(-1, keepdim=True)
gumbel = torch.nn.functional.gumbel_softmax


def gumbel_argmax(logits, tau=1.0, hard=True, dim=-1):
    """For checking old revisions: the Gumbel path with its noise set to zero."""
    p = torch.softmax(logits / tau, dim)
    return torch.nn.functional.one_hot(p.argmax(dim), p.shape[dim]).to(p.dtype) - p.detach() + p


torch.nn.functional.gumbel_softmax = gumbel_argmax


def official():
    raw = yaml.YAML(typ="safe").load(pathlib.Path(sys.argv[1], "dreamerv3/configs.yaml"))
    config = elements.Config(raw["defaults"]).update(raw["atari100k"]).agent
    config = elements.Config(config).update({
        r".*\.rssm": {"deter": DETER, "hidden": HIDDEN, "stoch": STOCH, "classes": CLASSES},
        r".*\.depth": DEPTH, r".*\.units": UNITS, "opt.warmup": 0,
        # Zero-initialised heads would hide errors in the first step.
        "rewhead.outscale": 1.0, "value.outscale": 1.0, "policy.outscale": 1.0,
    })
    config = config.update({k[9:]: yaml.YAML(typ="safe").load(v) for k, v in OVERRIDES
                            if k.startswith("official.")})
    obs = {
        "image": elements.Space(np.uint8, (64, 64, 3)), "reward": elements.Space(np.float32),
        "is_first": elements.Space(bool), "is_last": elements.Space(bool),
        "is_terminal": elements.Space(bool),
    }
    agent = object.__new__(Agent)
    agent.__init__(obs, {"action": elements.Space(np.int32, (), 0, ACTIONS)}, config)
    return agent


def port():
    cfg = OmegaConf.merge(
        {"trainer": {"accelerator": "cpu", "num_envs": 1, "total_frames": 1000},
         "model": {"deter": DETER, "hidden": HIDDEN, "discrete": CLASSES, "depth": DEPTH,
                   "units": UNITS, "act": "SiLU", "norm": True}},
        OmegaConf.load(ROOT / "configs/algorithm/dreamer.yaml")).dreamer_config
    cfg.rssm.stoch = STOCH
    cfg.compile = False
    cfg.warmup = 0
    cfg.perf = {"amp": "off", "tf32": False, "cudnn_benchmark": False, "channels_last": False}

    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(
        [f"{k}={v}" for k, v in OVERRIDES if not k.startswith("official.")]))

    class Act:
        n, shape = ACTIONS, (ACTIONS,)

    image = type("S", (), {"shape": (3, 64, 64)})()
    return DreamerV3(cfg, {"image": image}, Act())


def batch():
    rng = np.random.default_rng(0)
    first = np.zeros((B, T), bool)
    last = np.zeros((B, T), bool)
    term = np.zeros((B, T), bool)
    last[0, 4] = term[0, 4] = first[0, 5] = True  # terminated episode
    last[1, 6] = first[1, 7] = True               # truncated episode
    first[2, 0] = True
    act = rng.integers(0, ACTIONS, (B, T))
    act[last] = 0
    base = np.kron(rng.integers(0, 256, (B, T, 8, 8, 3)), np.ones((1, 1, 8, 8, 1)))
    return dict(
        image=base.astype(np.uint8), is_first=first, is_last=last, is_terminal=term,
        reward=(rng.normal(size=(B, T)) * 3).astype("f") * ~first, prevact=act,
        deter=np.tanh(rng.normal(size=(B, DETER))).astype("f"),
        stoch=np.eye(CLASSES, dtype="f")[rng.integers(0, CLASSES, (B, STOCH))])


def names(params):
    """official parameter name -> (port name, official array -> port array)."""
    lin = lambda x: x.T
    blk = lambda x: x.transpose(2, 1, 0)
    conv = lambda x: x.transpose(3, 2, 0, 1)
    same = lambda x: x
    # Heads: the official feature is [deter, stoch], the port's [stoch, deter].
    head = lambda x: np.concatenate([x[DETER:], x[:DETER]], 0).T

    def obs0(x):  # the official encoder flattens (H, W, C), the port (C, H, W)
        d, e = x[:DETER], x[DETER:]
        e = e.reshape(4, 4, -1, x.shape[1]).transpose(2, 0, 1, 3).reshape(-1, x.shape[1])
        return np.concatenate([d, e], 0).T

    out = {}

    def add(o, p, f):
        out[f"{o}/kernel"] = (f"{p}.weight", f)
        out[f"{o}/bias"] = (f"{p}.bias", same)

    def norm(o, p):
        out[f"{o}/scale"] = (f"{p}.weight", same)

    for i in range(3):
        add(f"dyn/dynin{i}", f"rssm._deter_net._dyn_in{i}.0", lin)
        norm(f"dyn/dynin{i}norm", f"rssm._deter_net._dyn_in{i}.1")
    add("dyn/dynhid0", "rssm._deter_net._dyn_hid.dyn_hid_0", blk)
    norm("dyn/dynhid0norm", "rssm._deter_net._dyn_hid.norm_0")
    add("dyn/dyngru", "rssm._deter_net._dyn_gru", blk)
    for i in range(2):
        add(f"dyn/prior{i}", f"rssm._img_net.img_net_{i}", lin)
        norm(f"dyn/prior{i}norm", f"rssm._img_net.img_net_n_{i}")
    add("dyn/priorlogit", "rssm._img_net.img_net_logit", lin)
    add("dyn/obs0", "rssm._obs_net.obs_net_0", obs0)
    norm("dyn/obs0norm", "rssm._obs_net.obs_net_n_0")
    add("dyn/obslogit", "rssm._obs_net.obs_net_logit", lin)
    for i in range(4):
        add(f"enc/cnn{i}", f"encoder.encoders.0.layers.{4 * i}", conv)
        norm(f"enc/cnn{i}norm", f"encoder.encoders.0.layers.{4 * i + 2}")
    add("dec/sp0", "decoder._cnn.sp0", blk)
    add("dec/sp1", "decoder._cnn.sp1.0", lin)
    norm("dec/sp1norm", "decoder._cnn.sp1.1")
    add("dec/sp2", "decoder._cnn.sp2", lambda x: x.reshape(x.shape[0], -1).T)
    out["dec/sp2/bias"] = ("decoder._cnn.sp2.bias", lambda x: x.reshape(-1))
    norm("dec/spnorm", "decoder._cnn.sp_norm.0")
    for j, i in enumerate((2, 1, 0)):
        add(f"dec/conv{i}", f"decoder._cnn.layers.{4 * j + 1}", conv)
        norm(f"dec/conv{i}norm", f"decoder._cnn.layers.{4 * j + 2}")
    add("dec/imgout", "decoder._cnn.layers.13", conv)
    heads = dict(rew=("reward", "reward", 1), con=("cont", "cont", 1),
                 pol=("actor", "actor", 3), val=("value", "value", 3))
    for o, (p, n, layers) in heads.items():
        for i in range(layers):
            add(f"{o}/mlp/linear{i}", f"{p}.mlp.layers.{n}_linear{i}", head if i == 0 else lin)
            norm(f"{o}/mlp/norm{i}", f"{p}.mlp.layers.{n}_norm{i}")
        key = next(k for k in params if k.startswith(f"{o}/head") and k.endswith("/kernel"))
        out[key] = (f"{p}.last.weight", lin)
        out[key.replace("/kernel", "/bias")] = (f"{p}.last.bias", lambda x: x.reshape(-1))
    missing = set(params) ^ set(out)
    assert not missing, sorted(missing)
    return out


def main():
    ours, theirs, data = port(), official(), batch()
    obs = {k: jnp.asarray(data[k]) for k in ("image", "reward", "is_first", "is_last", "is_terminal")}
    carry = ({}, dict(deter=jnp.asarray(data["deter"]), stoch=jnp.asarray(data["stoch"])), {})
    prevact = {"action": jnp.asarray(data["prevact"], jnp.int32)}

    seen = []
    inner = theirs.opt.opt

    def spy(grads, state, params=None):
        seen.append(grads)
        return inner.update(grads, state, params)

    theirs.opt.opt = optax.GradientTransformation(inner.init, spy)

    def step():
        _, (_, _, _, aux) = theirs.opt(theirs.loss, carry, obs, prevact, training=True, has_aux=True)
        theirs.slowval.update()
        return seen.pop(), aux

    state = nj.init(step)({}, seed=0)
    trainable = {k: v for k, v in state.items()
                 if k.split("/")[0] in ("dyn", "enc", "dec", "rew", "con", "pol", "val")}
    for k in list(state):  # start the slow critic as a copy, like the port
        if k.startswith("slowval/") and k.replace("slowval/", "val/", 1) in state:
            state[k] = state[k.replace("slowval/", "val/", 1)]
    mapping = names(trainable)
    own = dict(ours._named_params)
    assert {p for p, _ in mapping.values()} == set(own), set(own) ^ {p for p, _ in mapping.values()}
    with torch.no_grad():
        for k, (p, f) in mapping.items():
            own[p].copy_(torch.tensor(np.ascontiguousarray(f(np.asarray(state[k])))))
        for a, b in zip(ours.value.parameters(), ours._slow_value.parameters()):
            b.copy_(a)
    ours.clone_and_freeze()

    td = TensorDict({
        "image": torch.tensor(data["image"]).permute(0, 1, 4, 2, 3).float() / 255,
        "action": torch.nn.functional.one_hot(torch.tensor(data["prevact"]), ACTIONS).float(),
        "reward": torch.tensor(data["reward"])[..., None],
        "is_first": torch.tensor(data["is_first"]),
        "is_last": torch.tensor(data["is_last"])[..., None],
        "is_terminal": torch.tensor(data["is_terminal"])[..., None],
    }, batch_size=(B, T))
    initial = (torch.tensor(data["stoch"]), torch.tensor(data["deter"]))
    captured = {}
    ours._post_grad_hook = lambda: captured.update(
        {k: p.grad.numpy().copy() for k, p in ours._named_params.items()})
    pure = jax.jit(nj.pure(step))
    worst = 0.0
    for i in range(STEPS):
        state, (grads, mets) = pure(state, seed=0)
        _, own_mets = ours.update(td, initial)
        print(f"\n== update {i + 1}")
        for k in ("dyn", "rep", "image", "rew", "con", "policy", "value", "repval"):
            a, b = float(mets[f"loss/{k}"]), float(own_mets[f"loss/{k}"])
            worst = max(worst, abs(a - b) / max(abs(a), 1e-3))
            print(f"loss/{k:7} official {a:12.6f}  port {b:12.6f}  rel {abs(a - b) / max(abs(a), 1e-3):.1e}")
        for group in ("dyn", "enc", "dec", "rew", "con", "pol", "val"):
            ks = [k for k in mapping if k.startswith(group + "/")]
            cat = lambda xs: np.concatenate([np.asarray(x).reshape(-1) for x in xs])
            a = cat([mapping[k][1](np.asarray(grads[k])) for k in ks])
            b = cat([captured[mapping[k][0]] for k in ks])
            pa = cat([mapping[k][1](np.asarray(state[k])) for k in ks])
            pb = cat([ours._named_params[mapping[k][0]].detach().numpy() for k in ks])
            err = np.linalg.norm(a - b) / np.linalg.norm(a)
            worst = max(worst, err)
            print(f"grad/{group:4} |official| {np.linalg.norm(a):10.4g}  rel err {err:.1e}   "
                  f"params after step: rel err {np.linalg.norm(pa - pb) / np.linalg.norm(pa):.1e}")
    print(f"\nworst relative error {worst:.1e}")
    sys.exit(worst > 1e-2)


if __name__ == "__main__":
    main()
