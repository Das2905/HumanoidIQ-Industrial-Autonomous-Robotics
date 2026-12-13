"""RGB-D cameras of the cell (Sim): the G1's head camera (RealSense D435 class, 0.6 m from the stop zone) and the
close-range wrist camera on the gripper (D405 class). Both render colour and depth and map between pixels and the world.

The camera sits in the head and moves with the waist, so its pose comes from the robot's kinematics (joint encoders on
the real robot). A real camera's mounting pose is only known to a calibration accuracy: `calib_error` adds a fixed
random error to the pose that the renderer uses, while project/deproject keep the nominal pose, so every 3D estimate
carries a realistic extrinsic error. Depth gets per-pixel noise that grows with distance squared, as for active
stereo.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

from cad import params as P

W, H = 1280, 720                     # colour stream resolution
FOVY = 42.5                          # deg, vertical field of view (D435 colour: 69 x 42.5 deg)
WRIST_FOVY = 58.0                    # deg, wrist camera (D405 depth: 87 x 58 deg)
ROI = 256                            # px, crop around the conveyor's stop zone
NET = 128                            # px, crop size fed to the network (ROI downsampled 2 x)
DEPTH_SIGMA_1M = 0.002               # m, depth noise at 1 m (scales with z^2); D435-class RMS error is ~2 % at 2 m


class RGBDCamera:
    depth_sigma_1m = DEPTH_SIGMA_1M
    calib_sigma = (0.001, 0.25)                                             # m, deg (1 sigma)

    def __init__(self, m, name="head_cam", width=W, height=H, fovy=FOVY):
        self.m = m
        self.cam = m.camera(name).id
        self.width, self.height = width, height
        self.r = mujoco.Renderer(m, height, width)
        self.rd = mujoco.Renderer(m, height, width)
        self.rd.enable_depth_rendering()
        self.fy = self.fx = height / 2 / np.tan(np.radians(fovy) / 2)
        self.cx, self.cy = width / 2, height / 2
        self.err_pos = np.zeros(3)
        self.err_rot = R.identity()
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[:] = 0                                            # markers (the light barrier) are not real

    def calib_error(self, rng):
        """Draw a fixed extrinsic calibration error (applied to rendering only)."""
        self.err_pos = rng.normal(0, self.calib_sigma[0], 3)
        self.err_rot = R.from_rotvec(np.radians(rng.normal(0, self.calib_sigma[1], 3)))

    # -------------------------------------------------------------- pose
    def nominal_pose(self, d):
        """Camera position and rotation (columns: camera x right, y up, z backwards) as the robot believes it."""
        return d.cam_xpos[self.cam].copy(), d.cam_xmat[self.cam].reshape(3, 3).copy()

    def _true_camera(self, d):
        p, Rm = self.nominal_pose(d)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = self.cam
        return cam, p + self.err_pos, self.err_rot.as_matrix() @ Rm

    def _render(self, renderer, d):
        renderer.update_scene(d, camera=self.cam, scene_option=self.opt)
        if np.any(self.err_pos) or not np.allclose(self.err_rot.as_quat(), [0, 0, 0, 1]):
            _, p, Rm = self._true_camera(d)
            for c in renderer.scene.camera:                                   # both eyes of the mjvScene
                c.pos[:] = p
                c.forward[:] = -Rm[:, 2]
                c.up[:] = Rm[:, 1]
        return renderer.render()

    # -------------------------------------------------------------- capture
    def capture(self, d, rng=None):
        """Colour (H x W x 3, uint8) and depth (H x W, metres along the optical axis), with depth noise if rng."""
        rgb = self._render(self.r, d)
        depth = self._render(self.rd, d).astype(np.float32)
        if rng is not None:
            depth = depth + rng.normal(0, 1, depth.shape).astype(np.float32) * self.depth_sigma_1m * depth ** 2
        return rgb, depth

    # -------------------------------------------------------------- geometry (nominal pose)
    def project(self, d, pw):
        """World point -> (u, v) pixel and depth z."""
        p, Rm = self.nominal_pose(d)
        pc = Rm.T @ (np.asarray(pw, float) - p)
        z = -pc[2]
        return np.array([self.cx + self.fx * pc[0] / z, self.cy - self.fy * pc[1] / z]), z

    def ray(self, d, uv):
        """Unit ray through pixel (u, v), and the camera position, in world coordinates."""
        p, Rm = self.nominal_pose(d)
        dc = np.array([(uv[0] - self.cx) / self.fx, -(uv[1] - self.cy) / self.fy, -1.0])
        dw = Rm @ dc
        return p, dw / np.linalg.norm(dw)

    def on_plane(self, d, uv, z_plane):
        """Where the ray through pixel (u, v) meets the horizontal plane z = z_plane (world)."""
        p, dw = self.ray(d, uv)
        return p + dw * (z_plane - p[2]) / dw[2]

    def points(self, d, depth, u0=0, v0=0, w=None, h=None):
        """World points of a block of pixels (nominal pose): h x w x 3."""
        w = w or depth.shape[1] - u0; h = h or depth.shape[0] - v0
        p, Rm = self.nominal_pose(d)
        vv, uu = np.mgrid[v0:v0 + h, u0:u0 + w].astype(np.float32) + 0.5    # pixel centres
        z = depth[v0:v0 + h, u0:u0 + w]
        pc = np.stack([(uu - self.cx) / self.fx * z, -(vv - self.cy) / self.fy * z, -z], axis=-1)
        return p + pc @ Rm.T

    def deproject(self, d, uv, depth):
        """Pixel and depth (along the optical axis) -> world point."""
        p, Rm = self.nominal_pose(d)
        pc = np.array([(uv[0] - self.cx) / self.fx * depth, -(uv[1] - self.cy) / self.fy * depth, -depth])
        return p + Rm @ pc

    # -------------------------------------------------------------- region of interest
    def stop_zone_centre(self, cell):
        """World point at the middle of where parts come to rest at the light barrier."""
        return np.array([P.CONV["centre_x"], cell.barrier_y + 0.035, P.SURFACE_Z])

    def roi(self, d, cell):
        """Top-left pixel of the ROI x ROI crop centred on the stop zone (follows the head as the waist moves)."""
        uv, _ = self.project(d, self.stop_zone_centre(cell))
        u0 = int(np.clip(round(uv[0]) - ROI // 2, 0, self.width - ROI))
        v0 = int(np.clip(round(uv[1]) - ROI // 2, 0, self.height - ROI))
        return u0, v0


class HeadCamera(RGBDCamera):
    """Head camera, D435 class: 1280 x 720 colour, depth noise 2 mm x z^2, mounting known to 1 mm / 0.25 deg."""


class WristCamera(RGBDCamera):
    """Close-range RGB-D on the gripper, D405 class (made for 7-50 cm): 640 x 480, 58 deg vertical field, depth noise
    about 0.3 mm at 12 cm. Mounted on the gripper, so its pose error is the hand-eye calibration: 0.5 mm / 0.25 deg."""
    depth_sigma_1m = 0.02
    calib_sigma = (0.0005, 0.25)

    def __init__(self, m):
        super().__init__(m, "wrist_cam", 640, 480, WRIST_FOVY)
