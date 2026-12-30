import copy
import math

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn

from src.components.ema import polyak_update

from .dreamerv3 import DreamerV3


class DreamerPro(DreamerV3):
    """DreamerPro: DreamerV3 without a decoder, trained on prototype assignments.

    Two randomly translated views of the batch are encoded and rolled out. ``swav``
    predicts the other view's assignment from the embedding, ``temp`` the own one from
    the RSSM features, ``norm`` keeps the projections near unit length. The targets are
    Sinkhorn assignments of an EMA encoder. Needs image observations.
    """

    def build_extra(self, config):
        if not self.is_image:
            raise ValueError("DreamerPro translates images; it needs an image observation.")
        # A plain dict: the compiled step cannot trace an OmegaConf object.
        self.cfg = cfg = OmegaConf.to_container(config.dreamer_pro, resolve=True)
        self.prototypes = nn.Parameter(torch.randn(cfg["num_prototypes"], cfg["proto_dim"]))
        self.obs_proj = nn.Linear(self.embed_dim, cfg["proto_dim"])
        self.feat_proj = nn.Linear(self.feat_dim, cfg["proto_dim"])
        self.ema_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.ema_obs_proj = copy.deepcopy(self.obs_proj).requires_grad_(False)
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))
        # 0 while the prototypes are frozen. Multiplies their gradient.
        self.register_buffer("prototypes_free", torch.zeros(()))

    @torch.no_grad()
    def before_update(self, sample):
        """Unit-length prototypes and the EMA step."""
        updates = int(self.updates)
        self.prototypes.copy_(F.normalize(self.prototypes, dim=-1))
        if updates % self.cfg["ema_update_every"] == 0:
            mix = self.cfg["ema_update_fraction"] if updates else 1.0
            polyak_update(self.encoder.parameters(), self.ema_encoder.parameters(), mix)
            polyak_update(self.obs_proj.parameters(), self.ema_obs_proj.parameters(), mix)
        self.updates.fill_(updates + 1)
        self.prototypes_free.fill_(updates + 1 >= self.cfg["freeze_prototypes_iters"])

    def representation_losses(self, post):
        # The rollout reads the carry of the first row, and it zeroes the action of
        # every episode's first row, so rolling out `post` again changes nothing else.
        sample = post.select("state", "belief", "action", "is_init", ("next", self.obs_key))
        sample = torch.cat([sample.detach()] * 2, 0)
        cfg, aug = self.cfg, self.cfg["aug"]
        with torch.no_grad():
            images = random_translate(
                sample["next", self.obs_key], int(aug["max_delta"]),
                same_across_time=aug["same_across_time"], bilinear=aug["bilinear"],
            )
            sample["next", self.obs_key] = images
            target = F.normalize(self.ema_obs_proj(self.ema_encoder(images)), dim=-1)
        views = self.observe(sample)

        free = self.prototypes_free
        prototypes = free * self.prototypes + (1 - free) * self.prototypes.detach()
        prototypes = F.normalize(prototypes, dim=-1)
        losses = proto_losses(
            self.obs_proj(views["next", "encoded_latents"]),
            self.feat_proj(self.features(views)), target, prototypes,
            warm_up=cfg["warm_up"], temperature=cfg["temperature"],
            eps=cfg["sinkhorn_eps"], iters=cfg["sinkhorn_iters"],
        )
        return {k: v for k, v in losses.items() if self.scales[k]}, {}


def proto_losses(obs_proj, feat_proj, target, prototypes, *, warm_up, temperature, eps, iters):
    """``swav``, ``temp`` and ``norm`` for ``(2B, T, P)`` projections of two views.

    ``target`` and ``prototypes`` are unit length. The first ``warm_up`` steps of each
    sequence are left out of the assignments.
    """
    def scores(x):  # (K, 2B, T - warm_up)
        return (x @ prototypes.T).permute(2, 0, 1)[:, :, warm_up:]

    def log_probs(x):
        return F.log_softmax(scores(F.normalize(x, dim=-1)) / temperature, dim=0)

    with torch.no_grad():
        q1, q2 = (sinkhorn(s, eps, iters) for s in scores(target).chunk(2, 1))
    obs1, obs2 = log_probs(obs_proj).chunk(2, 1)
    swav = -0.5 * ((q2 * obs1).sum(0).mean() + (q1 * obs2).sum(0).mean())
    temp = -(torch.cat([q1, q2], 1) * log_probs(feat_proj)).sum(0).mean()
    norm = sum((x.norm(dim=-1) - 1).square().mean() for x in (obs_proj, feat_proj))
    return {"swav": swav, "temp": temp, "norm": norm}


def sinkhorn(scores, eps, iters):
    """Balanced soft assignment of N samples to K prototypes from ``(K, *N)`` scores.

    Alternately normalises rows and columns in log space, so that every prototype
    receives the same mass. Each sample's assignment sums to one.
    """
    K = scores.shape[0]
    log_q = F.log_softmax(scores.reshape(-1) / eps, dim=0).reshape(K, -1)
    N = log_q.shape[1]
    for _ in range(iters):
        log_q = log_q - torch.logsumexp(log_q, 1, keepdim=True) - math.log(K)
        log_q = log_q - torch.logsumexp(log_q, 0, keepdim=True) - math.log(N)
    return torch.exp(log_q + math.log(N)).reshape(scores.shape)


def random_translate(x, pad, same_across_time=False, bilinear=False):
    """Shift ``(B, T, C, H, W)`` images by up to ``pad`` pixels, repeating the border.

    The shift is drawn per image, or per sequence with ``same_across_time``.
    """
    B, T, C, H, W = x.shape
    padded = F.pad(x.flatten(0, 1), (pad,) * 4, "replicate")
    size = torch.tensor([W + 2 * pad, H + 2 * pad], device=x.device, dtype=x.dtype)
    # Pixel centres of the top left H x W crop in grid_sample's [-1, 1] coordinates.
    ys, xs = (torch.arange(n, device=x.device, dtype=x.dtype) for n in (H, W))
    crop = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), -1)
    shift = torch.randint(
        0, 2 * pad + 1, (B, 1 if same_across_time else T, 1, 1, 2), device=x.device
    ).expand(-1, T, -1, -1, -1).flatten(0, 1)
    grid = (2 * (crop + shift) + 1) / size - 1
    out = F.grid_sample(
        padded, grid, mode="bilinear" if bilinear else "nearest", align_corners=False
    )
    return out.reshape(B, T, C, H, W)
