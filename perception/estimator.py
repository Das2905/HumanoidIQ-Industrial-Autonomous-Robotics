"""Part pose estimation from the head RGB-D camera, for the pick-and-place loop (Sim).

Three estimators with one interface, `estimate(cell, rng) -> dict(name, pos, yaw)` (pos: part centre, world, m; yaw:
heading of the part's long axis modulo pi):

  TruthEstimator      the simulator's ground truth (milestone 1)
  NetEstimator        PartNet on the colour + height crop (perception/net.py, trained on synthetic images)
  ClassicalEstimator  no learning: belt-plane subtraction in the depth image, the largest blob, rules on its size
                      and height for the class, footprint for the centre and heading

With `wrist=True` (default) a camera estimator also has a WristRefiner: once the gripper hovers above the first
estimate, the wrist camera measures centre and heading again from about 12 cm, which removes most of the head
camera's calibration error.

The camera estimators render the head camera with a calibration error drawn once per estimator (one robot), and
turn pixels into world points through the robot's nominal camera pose.
"""
import os
import numpy as np
from scipy import ndimage

from cad import params as P
from sim.camera import HeadCamera, ROI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = list(P.COMPONENTS)
HEIGHT_STEP = 0.00025                 # m per height count in the network input


def wrap_half_pi(a):
    return (a + np.pi / 2) % np.pi - np.pi / 2


def half_height(name):
    from sim.pick_place import GEOM
    return GEOM[name]["half_h"]


# ------------------------------------------------------------------ crops
def roi_points(cam, d, depth, u0, v0, size=ROI):
    """World points of every ROI pixel (nominal camera pose): size x size x 3."""
    return cam.points(d, depth, u0, v0, size, size)


def height_map(cam, d, depth, u0, v0, size=ROI):
    """Height above the belt plane of every ROI pixel."""
    return roi_points(cam, d, depth, u0, v0, size)[..., 2] - P.SURFACE_Z


def to_net(rgb_roi, h_roi):
    """256 x 256 ROI -> 128 x 128 network crop (2 x 2 mean), height quantised to uint8."""
    s = rgb_roi.shape[0] // 2
    rgb = rgb_roi.reshape(s, 2, s, 2, 3).mean((1, 3)).round().astype(np.uint8)
    h = h_roi.reshape(s, 2, s, 2).mean((1, 3))
    return rgb, np.clip(np.round(h / HEIGHT_STEP), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ estimators
class TruthEstimator:
    label = "ground truth"
    refiner = None

    def __init__(self, cell, rng=None):
        pass

    def estimate(self, cell, rng, name):
        pos, rot = cell.part_pose(name)
        return dict(name=name, pos=pos, yaw=wrap_half_pi(rot.as_euler("ZYX")[0]))


class _CameraEstimator:
    def __init__(self, cell, rng, wrist=True):
        self.cam = HeadCamera(cell.m)
        self.cam.calib_error(rng)                                            # this robot's calibration error
        self.refiner = WristRefiner(cell, rng) if wrist else None

    def new_robot(self, rng):
        """A fresh calibration error for both cameras (one trial episode = one robot)."""
        self.cam.calib_error(rng)
        if self.refiner:
            self.refiner.cam.calib_error(rng)

    def capture(self, cell, rng):
        rgb, depth = self.cam.capture(cell.d, rng)
        u0, v0 = self.cam.roi(cell.d, cell)
        return rgb[v0:v0 + ROI, u0:u0 + ROI], depth, u0, v0

    def search(self, cell, rng, name):
        """Recovery (phase 7): find a part that is already known (`name`) anywhere on the belt, not only in the stop
        zone: after a drop it can bounce far from where it was picked. Depth only, the whole head-camera image: the
        largest blob 4-60 mm above the belt, short of the end stop, and 10 mm clear of the far side guide: the head
        camera sees that guide's inner face, which its calibration error can shift into the belt (the near guide's
        inner face is hidden from it). None if there is none
        (the part fell off the belt or is out of view)."""
        _, depth = self.cam.capture(cell.d, rng)
        pts = self.cam.points(cell.d, depth)
        dx = pts[..., 0] - P.CONV["centre_x"]
        belt = ((dx > -cell.belt_half_w) & (dx < cell.belt_half_w - 0.005) & (pts[..., 1] > END_STOP_Y + 0.008)
                & (pts[..., 1] < cell.belt_cy + cell.belt_half_l))
        h = height_above_belt(pts, belt)
        above_guide = ((dx > -cell.belt_half_w) & (dx < cell.belt_half_w + 0.004) & (pts[..., 1] > END_STOP_Y + 0.008)
                       & (h > P.CONV["side_guide_h"] / 1000 + 0.004))      # e.g. a part standing at the far guide
        on = (belt | above_guide) & (h > 0.004) & (h < 0.06)
        obj = ndimage.binary_opening(on, iterations=1)
        lab, n = ndimage.label(obj)
        if n == 0:
            return None
        area = ndimage.sum((depth / self.cam.fx) ** 2 * obj, lab, range(1, n + 1))     # m^2 per blob
        blob = None
        for i in np.argsort(area)[::-1]:
            if area[i] < 200e-6:                                             # under a third of a bolt's top view
                break
            cand = lab == i + 1
            xy = pts[cand][:, :2]
            _, evec = np.linalg.eigh(np.cov((xy - xy.mean(0)).T))
            across = xy @ evec[:, 0]
            if np.percentile(across, 99) - np.percentile(across, 1) > 0.007:  # a part, not a sliver of a guide's face
                blob = cand; break
        if blob is None:
            return None
        centre, yaw = footprint_pose(pts[blob][:, :2], h[blob], name)
        return dict(name=name, pos=np.array([centre[0], centre[1], P.SURFACE_Z + half_height(name)]), yaw=float(yaw),
                    searched=True)


class NetEstimator(_CameraEstimator):
    label = "PartNet (learned)"

    def __init__(self, cell, rng, wrist=True, weights=os.path.join(ROOT, "models", "partnet.pt")):
        super().__init__(cell, rng, wrist)
        import torch
        from perception.net import PartNet
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        self.classes = ck["classes"]
        self.model = PartNet(len(self.classes)); self.model.load_state_dict(ck["state"]); self.model.eval()
        torch.set_num_threads(1)                                             # one per trial worker

    def estimate(self, cell, rng, name=None):
        import torch
        from perception.net import to_tensor, yaw_from_vec
        rgb, depth, u0, v0 = self.capture(cell, rng)
        rgb_n, h_n = to_net(rgb, height_map(self.cam, cell.d, depth, u0, v0))
        with torch.no_grad():
            logits, uv, y = self.model(to_tensor(rgb_n[None], h_n[None]))
        prob = torch.softmax(logits, 1)[0].numpy()
        c = self.classes[int(prob.argmax())]
        uv_full = np.array([u0, v0]) + 2 * uv[0].numpy()
        pos = self.cam.on_plane(cell.d, uv_full, P.SURFACE_Z + half_height(c))
        return dict(name=c, pos=pos, yaw=float(yaw_from_vec(y[0].numpy())), conf=float(prob.max()))


class ClassicalEstimator(_CameraEstimator):
    """Depth-only, no learning. Thresholds come from the CAD dimensions of the five parts."""
    label = "classical (depth blob + rules)"

    def estimate(self, cell, rng, name=None):
        rgb, depth, u0, v0 = self.capture(cell, rng)
        pts = roi_points(self.cam, cell.d, depth, u0, v0)
        h = pts[..., 2] - P.SURFACE_Z
        on_belt = np.abs(pts[..., 0] - P.CONV["centre_x"]) < cell.belt_half_w - 0.008     # inside the side rails
        obj = ndimage.binary_opening(on_belt & (h > 0.003), iterations=1)
        lab, n = ndimage.label(obj)
        if n == 0:
            return None
        blob = lab == (np.argmax(ndimage.sum(obj, lab, range(1, n + 1))) + 1)
        xy, hb = pts[blob][:, :2], h[blob]
        hmax = np.percentile(hb, 95)
        c0 = xy.mean(0)
        ev, evec = np.linalg.eigh(np.cov((xy - c0).T))
        along = (xy - c0) @ evec[:, 1]; across = (xy - c0) @ evec[:, 0]
        length = np.percentile(along, 99) - np.percentile(along, 1)
        width = np.percentile(across, 99) - np.percentile(across, 1)
        if hmax > 0.025:
            c = "housing"
        elif length > 1.8 * width:
            c = "shaft" if length > 0.072 else "bolt"
        else:                                                               # round: tell them apart by the bore
            filled = ndimage.binary_fill_holes(blob)
            hole = filled & ~blob & (h < 0.004)
            px_area = (np.median(depth) / self.cam.fx) ** 2                 # m^2 per pixel, roughly
            c = "bearing" if hole.sum() * px_area > 180e-6 else "gear"
        centre, yaw = footprint_pose(xy, hb, c)
        return dict(name=c, pos=np.array([centre[0], centre[1], P.SURFACE_Z + half_height(c)]), yaw=float(yaw))


END_STOP_Y = P.conveyor_centre_y() - P.CONV["length"] / 2000 + 0.008         # inner face of the belt's end stop


def rack_compartment(xy):
    """(col, row) of the rack compartment whose interior contains the point xy, and its centre; None if the point is
    on a wall or outside the rack."""
    r = P.RACK; half = r["cell"] / 2000
    for col in range(r["cols"]):
        for row in range(r["rows"]):
            cx, cy = P.rack_slot_xy(col, row)
            if abs(xy[0] - cx) < half and abs(xy[1] - cy) < half:
                return (col, row), np.array([cx, cy])
    return None


def rack_interior(pts, margin=0.003):
    """Mask of the points inside any rack compartment, `margin` away from its walls."""
    r = P.RACK; half = r["cell"] / 2000 - margin
    inside = np.zeros(pts.shape[:-1], bool)
    for col in range(r["cols"]):
        for row in range(r["rows"]):
            cx, cy = P.rack_slot_xy(col, row)
            inside |= (np.abs(pts[..., 0] - cx) < half) & (np.abs(pts[..., 1] - cy) < half)
    return inside


def height_above_belt(pts, belt):
    """Height of each point above the belt plane fitted to the image itself (robust least squares on the belt pixels):
    at 1 m, the head camera's 0.25 deg calibration error alone tilts the belt by 4 mm."""
    z = pts[..., 2]
    sel = belt & (np.abs(z - P.SURFACE_Z) < 0.012)
    for tol in (None, 0.004, 0.002):
        if tol is not None:
            sel = sel & (np.abs(z - plane) < tol)
        X = np.c_[pts[sel][:, 0], pts[sel][:, 1], np.ones(int(sel.sum()))]
        coef = np.linalg.lstsq(X, z[sel], rcond=None)[0]
        plane = coef[0] * pts[..., 0] + coef[1] * pts[..., 1] + coef[2]
    return z - plane


def footprint_pose(xy, hb, c):
    """Centre and heading from the 3D points of a part seen from above (world xy, height above the belt).
    Long parts: middle of the length along the main axis, across it the centre of the top face. Round parts: centre
    of the top face (the annulus of a bearing or gear is centred on the axis)."""
    hmax = np.percentile(hb, 95)
    top = hb > 0.6 * hmax
    c0 = xy.mean(0)
    if c not in ("shaft", "bolt", "housing"):
        return xy[top].mean(0), 0.0
    _, evec = np.linalg.eigh(np.cov((xy - c0).T))
    major = evec[:, 1]
    along = (xy - c0) @ major
    mid = (np.percentile(along, 99) + np.percentile(along, 1)) / 2
    off = ((xy[top] - c0) @ evec[:, 0]).mean()
    return c0 + mid * major + off * evec[:, 0], wrap_half_pi(np.arctan2(major[1], major[0]))


class WristRefiner:
    """Second look with the wrist camera from the hover pose above the first estimate: the class stays, centre and
    heading are measured again from close range (no learning; footprint geometry as in the classical baseline)."""

    def __init__(self, cell, rng):
        from sim.camera import WristCamera
        self.cam = WristCamera(cell.m)
        self.cam.calib_error(rng)

    last = None                                                              # (rgb, points, camera) of the last look

    def refine(self, cell, rng, est, region="belt"):
        """`region`: "belt" (between the side guides, short of the end stop) or "rack" (inside a compartment, the
        walls masked out; for a re-pick)."""
        rgb, depth = self.cam.capture(cell.d, rng)
        pts = self.cam.points(cell.d, depth)
        self.last = (rgb, pts, self.cam)                                     # the inspection reuses this capture
        h = pts[..., 2] - P.SURFACE_Z
        near = np.hypot(pts[..., 0] - est["pos"][0], pts[..., 1] - est["pos"][1]) < 0.06
        if region == "rack":
            on_belt = rack_interior(pts)
        else:
            on_belt = (np.abs(pts[..., 0] - P.CONV["centre_x"]) < cell.belt_half_w - 0.008) & (pts[..., 1] > END_STOP_Y + 0.003)
        obj = ndimage.binary_opening(near & on_belt & (h > 0.003) & (h < 0.05), iterations=1)   # not the fingers
        lab, n = ndimage.label(obj)
        if n == 0:
            return None
        blob = lab == (np.argmax(ndimage.sum(obj, lab, range(1, n + 1))) + 1)
        if blob.sum() < 50:
            return None
        xy, hb, c = pts[blob][:, :2], h[blob], est["name"]
        if c in ROUND_PARTS:
            centre, yaw = footprint_pose(xy, hb, c)
            out = dict(est, pos=np.array([centre[0], centre[1], est["pos"][2]]), refined=True)
            top_h = float(np.percentile(hb, 95))
            if top_h > 2 * half_height(c) + 0.010:                          # not lying flat: on its edge or leaning
                out.update(upright=True, top_h=top_h, **tip_geometry(xy, hb, top_h))
            return out
        # long parts: the camera sits off the gripper axis, so one end can fall outside the image. Heading from the
        # footprint (unless it disagrees with the head camera, e.g. a cut-off housing looks square); across the axis
        # the top face; along it the end that is fully in view, plus half the length from the CAD.
        c0 = xy.mean(0)
        _, evec = np.linalg.eigh(np.cov((xy - c0).T))
        a_pca = np.arctan2(evec[1, 1], evec[0, 1])
        yaw = a_pca if abs(wrap_half_pi(a_pca - est["yaw"])) < np.radians(15) else est["yaw"]
        major = np.array([np.cos(yaw), np.sin(yaw)]); minor = np.array([-major[1], major[0]])
        along = (xy - c0) @ major
        top = hb > 0.6 * np.percentile(hb, 95)
        off = ((xy[top] - c0) @ minor).mean()
        lo, hi = np.percentile(along, 0.5), np.percentile(along, 99.5)
        edge = np.zeros_like(blob); edge[:3, :] = edge[-3:, :] = edge[:, :3] = edge[:, -3:] = True
        cut = (edge & blob)[blob]                                            # blob pixels on the image border
        L = PART_LENGTH[c]
        if cut.sum() >= 3 and abs(along[cut].mean()) > 0.25 * (hi - lo):
            mid = lo + L / 2 if along[cut].mean() > 0 else hi - L / 2       # trust the end that is in view
        else:
            mid = (lo + hi) / 2
        centre = c0 + mid * major + off * minor
        return dict(est, pos=np.array([centre[0], centre[1], est["pos"][2]]), yaw=float(wrap_half_pi(yaw)),
                    refined=True, cut=bool(cut.sum() >= 3))


ROUND_PARTS = ("gear", "bearing")


def tip_geometry(xy, hb, top_h):
    """For a round part standing on its edge or leaning (seen from above): which way to push its top so it falls
    flat, and where. Seen from above it is a strip along its face; its axis (the narrow direction) is the push
    direction, towards the belt centre across the belt, upstream (+y) along it. Returns the push direction, the top
    ridge and how far the part reaches back against the push (to start the push clear of it)."""
    c0 = xy.mean(0)
    _, evec = np.linalg.eigh(np.cov((xy - c0).T))
    ax = evec[:, 0]
    if abs(ax[0]) > abs(ax[1]):
        ax = ax * (1.0 if c0[0] < P.CONV["centre_x"] else -1.0) * np.sign(ax[0])
    else:
        ax = ax * np.sign(ax[1])
    ridge = xy[hb > top_h - 0.006].mean(0)
    along = (xy - ridge) @ ax
    return dict(push_dir=ax, ridge=ridge, back=float(along.min()), front=-float(along.max()))
PART_LENGTH = {"shaft": P.SHAFT["length"] / 1000, "bolt": (P.BOLT["length"] + P.BOLT["head_h"]) / 1000,
               "housing": P.HOUSING["size"][0] / 1000}                     # along the part's x axis (CAD)


ESTIMATORS = {"truth": TruthEstimator, "net": NetEstimator, "classical": ClassicalEstimator}
