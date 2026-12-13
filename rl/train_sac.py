"""Train the closed-loop grasp policy with SAC (Soft Actor-Critic, Haarnoja et al. 2018) in rl/grasp_env.py (Sim).

Stable-Baselines3 SAC, MlpPolicy (two hidden layers of 256) on the 24 x 32 wrist height map and the 7 state values. The
start error is drawn wider in training (6 mm, 1 sigma) than the head camera's (4 mm), so the policy learns to look.
Every 20,000 steps the policy is tested on 200 fixed episodes; the best one is kept.

Behaviour cloning, then SAC: the actor is first fitted to the demonstrations (5 epochs), the critic is trained alone
on them (20,000 updates), then SAC fine-tunes both with a small fixed entropy bonus (0.01) and learning rate 1e-4.
With SAC's defaults (entropy bonus starting at 1, untrained critic) the first updates destroyed the cloned policy.
The cloned policy is tested before any SAC update, so the kept "best" policy is at least as good as cloning alone.

Demonstrations: before learning, the replay buffer gets 40,000 steps of the scripted grasp driven by the TRUE part
pose (rl/grasp_env.py expert_action, with action noise). Without them SAC almost never sees a successful grasp (a
random close happens far above the part) and learns never to close. The policy itself sees only the camera and its
own state; the demonstrations only show it that closing low and centred pays.

    uv run python rl/train_sac.py [--steps 400000] [--envs 8]   -> models/grasp_sac.zip, results/rl_training.json
"""
import argparse, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def make_env(rank, noise):
    def f():
        from rl.grasp_env import GraspEnv
        return GraspEnv(start_noise=noise, seed=1000 + rank)
    return f


def evaluate(model, env, n=200, seed0=10_000_000):
    ok = 0; steps = []
    for k in range(n):
        obs, info = env.reset(seed=seed0 + k)
        done = False; t = 0
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act); t += 1
            done = term or trunc
        ok += info["success"]; steps.append(t)
    return ok / n, float(np.mean(steps))


def main():
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from rl.grasp_env import GraspEnv
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--noise", type=float, default=0.006)
    ap.add_argument("--demos", type=int, default=40_000)
    ap.add_argument("--bc-epochs", type=int, default=5, help="pretrain the actor on the demonstrations")
    ap.add_argument("--critic-warmup", type=int, default=20_000, help="critic-only updates before SAC starts")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ent", default="0.01", help="entropy coefficient: a number, or 'auto'")
    ap.add_argument("--device", default="cpu")                             # small MLPs: the CPU is faster
    a = ap.parse_args()
    a.ent = a.ent if a.ent == "auto" else float(a.ent)
    venv = SubprocVecEnv([make_env(i, a.noise) for i in range(a.envs)], start_method="spawn")
    eval_env = GraspEnv(start_noise=0.004)
    model = SAC("MlpPolicy", venv, buffer_size=150_000, learning_starts=1_000, batch_size=256,
                learning_rate=a.lr, gamma=0.98, tau=0.005, train_freq=1, gradient_steps=2, ent_coef=a.ent,
                policy_kwargs=dict(net_arch=[256, 256]), device=a.device, seed=0, verbose=0)
    obs = venv.reset(); n_demo = 0; demo_ok = []
    while n_demo < a.demos:                                                 # demonstrations into the replay buffer
        acts = np.array(venv.env_method("expert_action"))
        new_obs, rewards, dones, infos = venv.step(acts)
        nxt = new_obs.copy()
        for i, done in enumerate(dones):
            if done:
                nxt[i] = infos[i]["terminal_observation"]; demo_ok.append(infos[i].get("success", False))
        model.replay_buffer.add(obs, nxt, acts, rewards, dones, infos)
        obs = new_obs; n_demo += a.envs
    print(f"{n_demo} demonstration steps, {len(demo_ok)} episodes, {np.mean(demo_ok) * 100:.1f} % successful", flush=True)
    if a.bc_epochs:                                                         # behaviour cloning: start from imitation
        rb = model.replay_buffer; n = rb.pos if not rb.full else rb.buffer_size
        o = torch.as_tensor(rb.observations[:n].reshape(-1, rb.obs_shape[0]), device=model.device)
        act = torch.as_tensor(rb.actions[:n].reshape(-1, rb.action_dim), device=model.device).clamp(-0.98, 0.98)
        opt = model.actor.optimizer
        for ep in range(a.bc_epochs):
            perm = torch.randperm(len(o)); tot = 0.0
            for i in range(0, len(o), 256):
                b = perm[i:i + 256]
                mean_actions, log_std, _ = model.actor.get_action_dist_params(o[b])
                loss = torch.nn.functional.mse_loss(torch.tanh(mean_actions), act[b])
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
            print(f"behaviour cloning epoch {ep + 1}: action error {tot / len(o):.4f}", flush=True)
    if a.critic_warmup:                                                     # critic learns the demonstrations' values
        from stable_baselines3.common.logger import configure                # while the actor stays as cloned
        model.set_logger(configure(None, []))
        for k in range(0, a.critic_warmup, 1000):
            keep = {n: w.clone() for n, w in model.actor.state_dict().items()}
            model.train(gradient_steps=1000, batch_size=256)
            model.actor.load_state_dict(keep)
        print(f"critic warm-up: {a.critic_warmup} updates", flush=True)
    curve = []; best = [-1.0]; t0 = time.time()
    out = os.path.join(ROOT, "models", "grasp_sac.zip")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sr, st = evaluate(model, eval_env)                                       # the starting point (cloned policy)
    curve.append(dict(steps=0, eval_success=sr, eval_steps=st, train_success=None, wall_s=0))
    print(f"      0 steps  test success {sr * 100:5.1f} % ({st:.1f} steps/episode)  (before SAC)", flush=True)
    best[0] = sr; model.save(out)

    class Every(BaseCallback):
        def __init__(self):
            super().__init__(); self.next = 20_000; self.succ = []

        def _on_step(self):
            for info, done in zip(self.locals["infos"], self.locals["dones"]):
                if done:
                    self.succ.append(info.get("success", False))
            if self.num_timesteps >= self.next:
                self.next += 20_000
                sr, st = evaluate(self.model, eval_env)
                train_sr = float(np.mean(self.succ[-500:])) if self.succ else 0.0
                curve.append(dict(steps=self.num_timesteps, eval_success=sr, eval_steps=st, train_success=train_sr,
                                  wall_s=round(time.time() - t0)))
                print(f"{self.num_timesteps:7d} steps  test success {sr * 100:5.1f} % ({st:.1f} steps/episode)  "
                      f"training episodes {train_sr * 100:5.1f} %  ({time.time() - t0:.0f} s)", flush=True)
                if sr > best[0]:
                    best[0] = sr; self.model.save(out)
            return True

    model.learn(total_timesteps=a.steps, callback=Every())
    if best[0] < 0:                                                         # too short for a test: keep the last
        model.save(out)
    res = dict(label="Sim (rl/grasp_env.py, SAC)", steps=a.steps, envs=a.envs, train_noise_m=a.noise,
               demo_steps=n_demo, demo_success=float(np.mean(demo_ok)),
               best_eval_success=best[0], wall_s=round(time.time() - t0), curve=curve)
    with open(os.path.join(ROOT, "results", "rl_training.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"best test success {best[0] * 100:.1f} %, saved {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
