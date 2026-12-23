"""Compare pinned DreamerV3 Atari with FastRL's Gymnasium preprocessing."""
import importlib.metadata
import sys
import types
from urllib.request import urlopen

import ale_py
import gymnasium as gym
import numpy as np

# The upstream class only uses these modules for the base class and space
# declarations. This trace exercises reset/step directly without JAX.
sys.modules["elements"] = types.ModuleType("elements")
embodied = types.ModuleType("embodied")
embodied.Env = object
sys.modules["embodied"] = embodied
revision = "e01491fad6434b2245a3b8ca201dd7faedcc458c"
url = f"https://raw.githubusercontent.com/danijar/dreamerv3/{revision}/embodied/envs/atari.py"
with urlopen(url, timeout=30) as response:
    source = response.read()
source = source.decode()
setting = "self.ale.setFloat('repeat_action_probability', 0.25 if sticky else 0.0)"
before_rom = source.replace("    " + setting + "\n", "")
before_rom = before_rom.replace("      path = ", "      " + setting + "\n      path = ", 1)
namespace = {}
exec(compile(source, url, "exec"), namespace)
AtariOriginal = namespace["Atari"]
namespace = {}
exec(compile(before_rom, url, "exec"), namespace)
AtariBeforeROM = namespace["Atari"]
gym.register_envs(ale_py)
print("versions", {p: importlib.metadata.version(p) for p in ("ale-py", "gymnasium", "Pillow", "opencv-python") if p != "opencv-python"})

for upstream_game, gym_game in (("bank_heist", "BankHeist"), ("up_n_down", "UpNDown"), ("pong", "Pong")):
    for Atari, variant in ((AtariOriginal, "upstream"), (AtariBeforeROM, "set-sticky-before-ROM")):
        cap = 600
        original = Atari(upstream_game, size=(64, 64), gray=False, noops=0,
                         sticky=False, actions="needed", length=4 * cap, seed=7)
        env = gym.make(f"ALE/{gym_game}-v5", frameskip=1,
                       repeat_action_probability=0.0, full_action_space=False)
        env = gym.wrappers.AtariPreprocessing(env, noop_max=0, frame_skip=4,
                                              screen_size=64, grayscale_obs=False)
        env = gym.wrappers.TimeLimit(env, max_episode_steps=cap)
        obs, _ = env.reset(seed=7)
        ref = original.step({"action": 0, "reset": True})
        assert list(original.actionset) == list(env.unwrapped.ale.getMinimalActionSet())
        source_ale = original.ale
        target_ale = env.unwrapped.ale
        rng = np.random.default_rng(7)
        pixels, raw, rewards, done = [], 0, 0, 0
        for step in range(1, cap + 1):
            action = int(rng.integers(env.action_space.n))
            ref = original.step({"action": action, "reset": False})
            obs, reward, terminated, truncated, _ = env.step(action)
            pixels.append(float(np.abs(ref["image"].astype(float) - obs).mean()))
            raw += int(not np.array_equal(source_ale.getScreenRGB(), target_ale.getScreenRGB()))
            rewards += int(reward != ref["reward"])
            done += int(bool(terminated or truncated) != bool(ref["is_last"]))
            if terminated or truncated or ref["is_last"]:
                break
        print(gym_game, variant, "steps", step,
              "reward_mismatches", rewards, "done_mismatches", done,
              "raw_screen_mismatches", raw, "pixel_mae", round(np.mean(pixels), 4),
              "JAX(last,terminal)", (ref["is_last"], ref["is_terminal"]),
              "Gym(terminated,truncated)", (terminated, truncated), flush=True)
        env.close()
