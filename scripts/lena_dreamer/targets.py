"""Fixed tensors for the FastRL return and JAX continuation conventions."""
import torch

from src.algorithms.dreamer.model.dreamerv3 import DreamerV3

gamma = 1 - 1 / 333
rewards = torch.tensor([[[0.], [1.], [2.], [4.]]])
values = torch.full_like(rewards, 5.)
empty = torch.zeros_like(rewards)
continuation = torch.tensor([[[1.], [.99], [.95], [.85]]])
fast = DreamerV3._lambda_return(None, empty, 1-continuation, rewards, values, values, gamma, .95)
jax_equivalent = DreamerV3._lambda_return(
    None, empty, 1-gamma*continuation, rewards, values, values, 1., .95
)
torch.testing.assert_close(fast, jax_equivalent)
last = empty.clone()
last[:, 2] = 1
truncated = DreamerV3._lambda_return(None, last, empty, rewards, values, values, gamma, .95)
terminal = DreamerV3._lambda_return(None, last, last, rewards, values, values, gamma, .95)
torch.testing.assert_close(truncated[:, 1], rewards[:, 2] + gamma * values[:, 2])
torch.testing.assert_close(terminal[:, 1], rewards[:, 2])
print("Matched imagined returns with scaled predictions:", fast.flatten().tolist())
print("Replay boundary target, truncation vs termination:", truncated[0, 1].item(), terminal[0, 1].item())
