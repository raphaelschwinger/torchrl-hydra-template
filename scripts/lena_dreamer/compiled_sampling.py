"""Does the compiled learner step sample imagined actions from the policy?

With TorchRL's default `rssm_scan_unroll=8` (torch 2.14.1, TorchRL 0.15.0) it does not:
from a nearly uniform policy, one action was drawn 35% of the time instead of 6%. The
losses look normal, so comparing them with the eager step does not show it. Run this
after every torch or TorchRL upgrade and after every change to how the step is compiled
(one GPU, up to 10 min to compile):

    python scripts/lena_dreamer/compiled_sampling.py [HYDRA_OVERRIDE ...]
    python scripts/lena_dreamer/compiled_sampling.py algorithm=r2dreamer algorithm/dreamer=12m

Weights and batch stay fixed. Exits with an error if a sampled frequency is further from
the policy's probability than chance allows.
"""
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import get_class
from omegaconf import OmegaConf
from tensordict import TensorDict
from torchrl.data import Composite, OneHot, Unbounded

B, T, ACTIONS, CALLS = 16, 64, 18, 8

with initialize_config_dir(str(ROOT / "configs"), version_base=None):
    cfg = compose("train", ["experiment=dreamer/atari100k",
                            "algorithm.dreamer_config.device=cuda", *sys.argv[1:]])
cfg = cfg.algorithm.dreamer_config
OmegaConf.set_struct(cfg, False)
for block in (cfg, *(v for v in cfg.values() if OmegaConf.is_dict(v))):
    if "device" in block:
        block.device = "cuda"

torch.manual_seed(0)
torch.set_float32_matmul_precision("high")
model = get_class(cfg._target_)(cfg, Composite(image=Unbounded((3, 64, 64))), OneHot(ACTIONS))

# Pass the imagined actions and the policy they should follow out of the compiled step.
actor_loss = model._learner.loss.actor_loss
forward = type(actor_loss).forward


def probed(self, td):
    losses, imagined = forward(self, td)
    losses["sampled"] = imagined["action"].detach().float().mean(0)
    losses["policy"] = imagined["logits"].detach().float().softmax(-1).mean(0)
    return losses, imagined


type(actor_loss).forward = probed

no = torch.zeros(B, T, 1, dtype=torch.bool)
batch = TensorDict(
    {"image": torch.rand(B, T, 3, 64, 64), "reward": torch.zeros(B, T, 1),
     "action": torch.eye(ACTIONS)[torch.randint(0, ACTIONS, (B, T))],
     "is_first": no, "is_last": no.clone(), "is_terminal": no.clone()}, (B, T)).to("cuda")
state = model.get_initial_state(B)
sample = model._to_sample(batch, (state["stoch"], state["deter"]))
stepper = model._learner.stepper
start = time.time()
if model._learner.needs_warmup:
    model._warmup(sample)
    step = stepper._train_step
else:
    step = stepper._forward_backward
print(f"compile {cfg.compile}: ready after {time.time() - start:.0f} s")
out = []
for _ in range(CALLS):
    result = step(stepper._prepare_sample(sample.clone()))
    out.append(torch.stack([result["sampled"], result["policy"]]).clone())
sampled, policy = torch.stack(out).mean(0)
gap = (sampled - policy).abs().max().item()
# Five standard deviations of a frequency over all calls and imagined trajectories.
limit = 5 * (policy.max() * (1 - policy.max()) / (CALLS * B * T)).sqrt().item()
print(f"most likely action {policy.max():.3f}, most sampled {sampled.max():.3f}, "
      f"largest gap {gap:.4f} (limit {limit:.4f})")
sys.exit("FAILED: imagined actions do not follow the policy" if not gap < limit else 0)
