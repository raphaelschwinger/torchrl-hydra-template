"""Use the FastRL Atari preprocessing and observation layout in TorchRL's recipe."""
from src.environments.factory import make_env


def make_atari(*, seed, env_index, num_envs, game):
    """Build one CPU stream. TorchRL owns seeding, the episode cap, and init tracking."""
    return make_env(
        name=f"ALE/{game}-v5",
        device="cpu",
        backend="gymnasium",
        gym_kwargs={
            "frame_skip": 1,
            "repeat_action_probability": 0.0,
            "full_action_space": False,
            "from_pixels": True,
            "pixels_only": False,
            "categorical_action_encoding": False,
        },
        gymnasium_wrappers=[
            {
                "_target_": "gymnasium.wrappers.AtariPreprocessing",
                "noop_max": 30,
                "frame_skip": 4,
                "screen_size": 64,
                "grayscale_obs": False,
                "terminal_on_life_loss": False,
                "scale_obs": False,
            }
        ],
        transforms=[
            {"_target_": "torchrl.envs.ToTensorImage"},
            {
                "_target_": "torchrl.envs.RenameTransform",
                "in_keys": ["pixels"],
                "out_keys": ["image"],
            },
        ],
    )
