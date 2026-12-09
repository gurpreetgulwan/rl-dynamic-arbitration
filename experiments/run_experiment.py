import numpy as np
from pathlib import Path
from envs.gridworld import GridWorld
from agents.model_based import ModelBased
from agents.model_free import Qlearning
from .configs import PRESETS

def run_episode(env, agent):
    ret = 0.0
    steps = 0
    s = env.reset()
    while True:
        a = agent.act(s)
        ns, r, done, truncated = env.step(a)
        agent.update(s, a, r, ns, done)
        s = ns
        ret += r
        steps += 1
        if done or truncated:
            updates = agent.n_updates
            return ret, steps, updates, done, truncated


cfg = PRESETS["stationary_slip"]
preset_name = cfg.name

n_seeds = len(cfg.seeds)
n_eps = cfg.n_episodes


mb_rets = np.zeros((n_seeds, n_eps))
mb_steps = np.zeros((n_seeds, n_eps))
mb_updates = np.zeros((n_seeds, n_eps))

for s_idx, seed in enumerate(cfg.seeds):
    env = GridWorld(slip_prob=cfg.slip_prob, shift=cfg.shift, max_steps=cfg.max_steps, seed=seed)
    model_based = ModelBased(env.nS, env.nA, gamma=cfg.gamma, eps=cfg.eps, seed=seed)
    for ep in range(n_eps):
        ret, steps, updates, done, truncated = run_episode(env, model_based)
        mb_rets[s_idx, ep] = ret
        mb_steps[s_idx, ep] = steps
        mb_updates[s_idx, ep] = updates

mb_mean_ret = mb_rets.mean(axis=0)
mb_std_ret = mb_rets.std(axis=0)
mb_mean_steps = mb_steps.mean(axis=0)
mb_std_steps = mb_steps.std(axis=0)
mb_mean_updates = mb_updates.mean(axis=0)
mb_std_updates = mb_updates.std(axis=0)


mf_rets = np.zeros((n_seeds, n_eps))
mf_steps = np.zeros((n_seeds, n_eps))
mf_updates = np.zeros((n_seeds, n_eps))

for s_idx, seed in enumerate(cfg.seeds):
    env = GridWorld(slip_prob=cfg.slip_prob, shift=cfg.shift, max_steps=cfg.max_steps, seed=seed)
    model_free = Qlearning(env.nS, env.nA, gamma=cfg.gamma, eps=cfg.eps, seed=seed)
    for ep in range(n_eps):
        ret, steps, updates, done, truncated = run_episode(env, model_free)
        mf_rets[s_idx, ep] = ret
        mf_steps[s_idx, ep] = steps
        mf_updates[s_idx, ep] = updates

mf_mean_ret = mf_rets.mean(axis=0)
mf_std_ret = mf_rets.std(axis=0)
mf_mean_steps = mf_steps.mean(axis=0)
mf_std_steps = mf_steps.std(axis=0)
mf_mean_updates = mf_updates.mean(axis=0)
mf_std_updates = mf_updates.std(axis=0)


results_dir = Path("results")
results_dir.mkdir(parents=True, exist_ok=True)
out_path = results_dir / f"{preset_name}_results"
np.savez_compressed(
    out_path,
    seeds=np.array(cfg.seeds),
    episodes=np.arange(cfg.n_episodes),

    mb_rets=mb_rets,
    mb_steps=mb_steps,
    mb_mean_ret=mb_mean_ret,
    mb_std_ret=mb_std_ret,
    mb_mean_steps=mb_mean_steps,
    mb_std_steps=mb_std_steps,
    mb_mean_updates=mb_mean_updates,
    mb_std_updates=mb_std_updates,

    mf_rets=mf_rets,
    mf_steps=mf_steps,
    mf_mean_ret=mf_mean_ret,
    mf_std_ret=mf_std_ret,
    mf_mean_steps=mf_mean_steps,
    mf_std_steps=mf_std_steps,
    mf_mean_updates=mb_mean_updates,
    mf_std_updates=mb_std_updates,
)
print(f"Saved results to {out_path}")
