"""DreamerV3 categorical and two-hot heads against the official definitions.

Reference: danijar/dreamerv3 embodied/jax/outs.py at e01491f. The end-to-end
check against the JAX code itself is scripts/lena_dreamer/official_parity.py.
"""

import torch

import src.components.distributions as dists
from src.algorithms.dreamer.rssm import RSSM


def _logits(scale=3.0, shape=(5, 4, 8), seed=0):
    return scale * torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _official_probs(logits, unimix):
    return (1 - unimix) * logits.softmax(-1) + unimix / logits.shape[-1]


def test_rsample_has_the_straight_through_gradient_whatever_is_drawn():
    weight = _logits(1.0, seed=1)
    expected_in = _logits().requires_grad_()
    (_official_probs(expected_in, 0.01) * weight).sum().backward()
    draws = []
    for seed in range(5):
        torch.manual_seed(seed)
        logits = _logits().requires_grad_()
        sample = dists.OneHotDist(logits, 0.01).rsample()
        (sample * weight).sum().backward()
        torch.testing.assert_close(logits.grad, expected_in.grad)
        assert ((sample == 0) | (sample == 1)).all() and (sample.sum(-1) == 1).all()
        draws.append(sample.detach())
    assert any(not torch.equal(draws[0], d) for d in draws[1:])


def test_rsample_draws_from_the_unimix_distribution():
    torch.manual_seed(0)
    logits = _logits(shape=(1, 8))
    freq = dists.OneHotDist(logits.expand(200_000, 8), 0.01).rsample().mean(0)
    torch.testing.assert_close(freq, _official_probs(logits, 0.01)[0], atol=5e-3, rtol=0)


def test_kl_loss_is_between_the_unimix_distributions():
    post, prior = _logits(12.0), _logits(12.0, seed=1)
    p, q = _official_probs(post, 0.01), _official_probs(prior, 0.01)
    expected = (p * (p.log() - q.log())).sum((-1, -2)).clip(min=1.0)
    rssm = RSSM.__new__(RSSM)
    torch.nn.Module.__init__(rssm)
    rssm._unimix_ratio = 0.01
    dyn, rep = rssm.kl_loss(post, prior, 1.0)
    torch.testing.assert_close(dyn, expected)
    torch.testing.assert_close(rep, expected)


def test_no_unimix_stays_finite_for_vanishing_categories():
    logits = torch.tensor([[200.0, 0.0, -200.0]], requires_grad=True)
    dist = dists.OneHotDist(logits, 0.0)
    (dist.entropy() + dist.log_prob(torch.tensor([[1.0, 0.0, 0.0]]))).sum().backward()
    assert logits.grad.isfinite().all()


def test_twohot_mode_is_the_bin_average():
    logits = _logits(2.0, (64, 255))
    dist = dists.symexp_twohot(logits, 255)
    exact = (dist.probs.double() * dist.bins.double()).sum(-1, keepdim=True)
    # The bins reach 4.9e8, so f32 probabilities carry that much rounding.
    torch.testing.assert_close(dist.mode().double(), exact, rtol=1e-4, atol=1.0)
    uniform = dists.symexp_twohot(torch.zeros(3, 255), 255)
    assert (uniform.mode() == 0).all()
