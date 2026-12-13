"""Compare grasp policies in the RL grasp environment (Sim): the SAC policy against the scripted milestone-1 grasp
from the same starts, and the scripted grasp with the true pose as the upper reference.

Each policy meets the same episodes (same seeds: part, pose, frictions, mass, start error). Start errors: 4 mm
(1 sigma, the head camera's) and 8 mm (a badly calibrated head camera).

    uv run python tools/eval_grasp.py [--n 1000]   -> results/rl_grasp_eval.{json,txt}
"""
import argparse, json, os, sys, time
from collections import defaultdict
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools"))
_W = {}


def _run(args):
    policy, noise, seeds = args
    from rl.grasp_env import GraspEnv, scripted_action
    if "env" not in _W:
        _W["env"] = GraspEnv()
    env = _W["env"]; env.start_noise = noise
    if policy == "sac" and "model" not in _W:
        import torch
        from stable_baselines3 import SAC
        torch.set_num_threads(1)
        _W["model"] = SAC.load(os.path.join(ROOT, "models", "grasp_sac.zip"), device="cpu")
    out = []
    for s in seeds:
        obs, info = env.reset(seed=int(s))
        done = False; t = 0
        while not done:
            if policy == "sac":
                act, _ = _W["model"].predict(obs, deterministic=True)
            else:
                act = scripted_action(env, use_truth=(policy == "scripted_truth"))
            obs, r, term, trunc, info = env.step(act); t += 1
            done = term or trunc
        out.append(dict(seed=int(s), part=info["part"], success=bool(info["success"]), steps=t,
                        timeout=bool(trunc)))
    return out


def main():
    from run_trials import wilson
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    t0 = time.time()
    seeds = np.arange(20_000_000, 20_000_000 + a.n)
    res = {}
    names = {"sac": "SAC policy (wrist depth, closed loop)", "scripted_head": "scripted, from the head estimate",
             "scripted_truth": "scripted, from the true pose (reference)"}
    with Pool(a.workers) as pool:
        for noise in (0.004, 0.008):
            for pol in names:
                rows = [r for ch in pool.map(_run, [(pol, noise, c) for c in np.array_split(seeds, a.workers * 4)])
                        for r in ch]
                res[f"{pol}@{noise * 1000:g}mm"] = rows
    lines = [f"Grasp policies in the RL grasp environment (Sim): {a.n} episodes each, the same episodes for every "
             f"policy; success = the part is held after a 6 cm lift; 95 % Wilson intervals", ""]
    summary = {}
    for noise in (4, 8):
        lines.append(f"start error {noise} mm (1 sigma)")
        for pol, label in names.items():
            rows = res[f"{pol}@{noise}mm"]
            k = sum(r["success"] for r in rows); lo, hi = wilson(k, len(rows))
            per = defaultdict(list)
            for r in rows:
                per[r["part"]].append(r["success"])
            steps = np.mean([r["steps"] for r in rows])
            summary[f"{pol}@{noise}mm"] = dict(success=k / len(rows), ci=[lo, hi], steps=float(steps),
                                               timeouts=sum(r["timeout"] for r in rows),
                                               per_part={p: float(np.mean(v)) for p, v in per.items()})
            lines.append(f"  {label:42s} {k:4d}/{len(rows)} = {100 * k / len(rows):5.1f} % ({100 * lo:.1f}-{100 * hi:.1f})"
                         f"  {steps:4.1f} steps  " + " ".join(f"{p} {100 * np.mean(v):.0f}" for p, v in sorted(per.items())))
        lines.append("")
    lines.append(f"evaluated in {time.time() - t0:.0f} s")
    with open(os.path.join(ROOT, "results", "rl_grasp_eval.json"), "w") as f:
        json.dump(dict(label="Sim", n=a.n, summary=summary), f, indent=1)
    open(os.path.join(ROOT, "results", "rl_grasp_eval.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
