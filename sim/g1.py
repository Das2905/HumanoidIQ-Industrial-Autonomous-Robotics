"""The Unitree G1 (MuJoCo Menagerie, thirdparty/unitree_g1) prepared for the workstation.

Milestone 1 keeps the legs fixed: the pelvis is welded to the world at standing height (no floating base, no
balance control), so the work is upper-body manipulation with the waist (3 joints) and the right arm (7 joints).
Walking and balance belong to a later milestone.
"""
import os
import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G1_XML = os.path.join(ROOT, "thirdparty", "unitree_g1", "g1.xml")
PELVIS_Z = 0.793                                        # standing height of the pelvis (Menagerie 'stand' keyframe)
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
RIGHT_ARM = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
             "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]
ARM_CHAIN = WAIST + RIGHT_ARM                           # the joints the right-hand IK moves
WRIST_BODY = "right_wrist_yaw_link"                     # the gripper is mounted here (where Unitree's rubber hand sits)
HAND_MOUNT_X = 0.0415                                   # rubber hand position on the wrist yaw link (Menagerie)


def g1_fixed_spec():
    """MjSpec of the G1 with the pelvis welded at standing height and the right rubber hand removed."""
    spec = mujoco.MjSpec.from_file(G1_XML)
    pelvis = spec.body("pelvis")
    spec.delete(pelvis.first_joint())                   # floating base -> fixed
    pelvis.pos = [0, 0, PELVIS_Z]
    for key in spec.keys:                               # keyframes lose the free joint's 7 qpos entries
        q = np.array(key.qpos)
        if len(q) == 36:
            key.qpos = q[7:].tolist()
    wrist = spec.body(WRIST_BODY)
    for g in list(wrist.geoms):
        if g.meshname == "right_rubber_hand":
            spec.delete(g)
    return spec
