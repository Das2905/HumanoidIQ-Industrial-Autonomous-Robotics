"""The trained SAC grasp policy (rl/train_sac.py) driving the G1's gripper in the full cell (phase 6, Sim).

The observation is built exactly as in rl/grasp_env.py from the G1's own wrist camera and gripper; each action is
turned into a 0.1 s straight-line TCP move, which the arm follows through the same collision-checked IK as every
other move. The policy starts at hover height above the head camera's estimate, with no extra wrist-camera look:
finding the part with the wrist camera is its job.
"""
import os
import numpy as np
import mujoco

from cad import params as P
from rl.grasp_env import (IMG_H, IMG_W, H_RANGE, T_MAX, DT, STEP_XY, STEP_Z, STEP_YAW, BOX_XY, MIN_TCP_Z, HOVER_Z,
                          MAX_OPEN, gripper_to_world)
from sim.ik import down_pose_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class GraspPolicy:
    def __init__(self, cell, rng, weights=os.path.join(ROOT, "models", "grasp_sac.zip")):
        import torch
        from stable_baselines3 import SAC
        torch.set_num_threads(1)
        self.model = SAC.load(weights, device="cpu")
        self.rng = rng
        m = cell.m
        self.cam = m.camera("wrist_cam").id
        self.renderer = mujoco.Renderer(m, IMG_H, IMG_W)
        self.renderer.enable_depth_rendering()
        self.opt = mujoco.MjvOption(); self.opt.sitegroup[:] = 0
        self.pads = [m.geom("pad_left").id, m.geom("pad_right").id]

    def _image(self, cell):
        self.renderer.update_scene(cell.d, camera=self.cam, scene_option=self.opt)
        depth = self.renderer.render()
        depth = depth + self.rng.normal(0, 1, depth.shape) * 0.02 * depth ** 2
        h = np.clip((cell.d.cam_xpos[self.cam][2] - depth) - P.SURFACE_Z, 0, H_RANGE) / H_RANGE
        return h.reshape(IMG_H // 2, 2, IMG_W // 2, 2).mean((1, 3)).astype(np.float32)

    def _pads(self, cell, name):
        t = [0.0, 0.0]; pg = cell.part_geoms[name]
        for i in range(cell.d.ncon):
            c = cell.d.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in self.pads and b in pg:
                    t[self.pads.index(a)] = 1.0
        return t

    def observe(self, cell, name, cmd, yaw0, t):
        p_tcp, _ = cell.tcp()
        pads = self._pads(cell, name)
        state = np.array([(p_tcp[2] - P.SURFACE_Z) * 10, (cmd[2] - p_tcp[2]) * 100, cell.finger_opening() / MAX_OPEN,
                          pads[0], pads[1], (cmd[3] - yaw0) / np.pi, t / T_MAX], np.float32)
        return np.concatenate([self._image(cell).ravel(), state])

    def run(self, cell, name, tcp, ang):
        """From hover above `tcp` with finger angle `ang`: act until the policy has gone down to grasp height (True)
        or time runs out.
        Returns (closed, TCP position, finger angle, steps)."""
        cmd = np.array([tcp[0], tcp[1], HOVER_Z, ang]); start = cmd.copy()
        ign = {cell.part_body[name]}
        for t in range(T_MAX):
            act, _ = self.model.predict(self.observe(cell, name, cmd, ang, t), deterministic=True)
            dxy = gripper_to_world(cmd[3], act[0], act[1]) * STEP_XY
            cmd[0] = np.clip(cmd[0] + dxy[0], start[0] - BOX_XY, start[0] + BOX_XY)
            cmd[1] = np.clip(cmd[1] + dxy[1], start[1] - BOX_XY, start[1] + BOX_XY)
            cmd[2] = np.clip(cmd[2] + act[2] * STEP_Z, MIN_TCP_Z, HOVER_Z)
            cmd[3] = cmd[3] + act[3] * STEP_YAW
            pm = down_pose_matrix(cmd[3])
            plan = cell.plan_linear(cmd[:3], pm, DT, ignore=ign)
            if plan is not None:
                cell.follow(plan)
            else:                                                           # not straight: joint move to the IK goal
                q, ep, _ = cell.plan_ik(cmd[:3], pm, q0=cell.q_cmd, ignore=ign)
                cell.move_joint(q, DT)
            if cmd[2] <= MIN_TCP_Z + 1e-6:                                  # down at grasp height: close (as in training)
                return True, cmd[:3].copy(), float(cmd[3]), t + 1
        return False, cmd[:3].copy(), float(cmd[3]), T_MAX
