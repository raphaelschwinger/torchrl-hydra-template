import torch
import torch.nn.functional as F

from src.algorithms.dreamer.networks import Projector

from .dreamerv3 import DreamerV3


class R2Dreamer(DreamerV3):
    """R2-Dreamer: DreamerV3 without a decoder, aligned by a Barlow Twins loss.

    ``barlow`` and ``infonce`` compare the projected RSSM features with the encoder's
    embedding. Set ``loss_scales.recon > 0`` to train a decoder as well.
    """

    def build_extra(self, config):
        self.lambd = float(config.r2dreamer.lambd)
        self.projector = Projector(self.feat_dim, self.embed_dim)

    def representation_losses(self, post):
        x1 = self.projector(self.features(post)).flatten(0, 1)
        # Without this detach both sides could collapse together.
        x2 = post["next", "encoded_latents"].detach().flatten(0, 1)
        losses = {}
        if self.scales["barlow"]:
            losses["barlow"] = barlow_loss(x1, x2, self.lambd)
        if self.scales["infonce"]:
            losses["infonce"] = infonce_loss(x1, x2)
        return losses, {}


def barlow_loss(x1, x2, lambd):
    """Barlow Twins between two ``(N, D)`` views: correlation matrix towards identity."""
    x1 = (x1 - x1.mean(0)) / (x1.std(0) + 1e-8)
    x2 = (x2 - x2.mean(0)) / (x2.std(0) + 1e-8)
    c = x1.T @ x2 / x1.shape[0]
    diagonal = torch.diagonal(c)
    invariance = (diagonal - 1).pow(2).sum()
    # The total minus the diagonal: a boolean mask has no static shape to compile.
    redundancy = c.pow(2).sum() - diagonal.pow(2).sum()
    return invariance + lambd * redundancy


def infonce_loss(x1, x2):
    """Contrastive loss: row i of ``x1`` should pick row i of ``x2``."""
    return F.cross_entropy(x1 @ x2.T, torch.arange(x1.shape[0], device=x1.device))
