"""Running grasp attempts: grasp poses, grasp results and the grasp executor.

Contracts other parts of the project rely on:
  * GraspExecutor().execute(gripper, obj, pose) returns a GraspResult
  * GraspPose.to_features() / GraspResult.to_row() use FEATURE_COLUMNS,
    with the LABEL_COLUMN last
  * execute(..., shake_test=obj) calls obj.run(gripper, obj, position,
    orientation, step) after the hold and stores its 0-1 result in
    GraspResult.shake_score (see ShakeTest)
  * GraspResult.shake_score is None (no shake test), 0.0 (grasp failed) or
    0-1 (held; higher = more stable). It is not part of to_row() or the dataset.
"""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pybullet as p
import pybullet_data

import config

FEATURE_COLUMNS = ["x", "y", "z", "roll", "pitch", "yaw"]
LABEL_COLUMN = "success"


@dataclass
class GraspPose:
    """Gripper pose relative to the object's centre.

    Position (metres) is the gripper origin. Orientation (roll, pitch, yaw in
    radians) is in the "grasp frame": all zeros means fingers pointing
    straight down, for every gripper. These six values are the classifier's
    input features.
    """
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float

    def position(self):
        """Return (x, y, z)."""
        return (self.x, self.y, self.z)

    def quaternion(self):
        """Return the orientation as a quaternion, for PyBullet."""
        return p.getQuaternionFromEuler((self.roll, self.pitch, self.yaw))

    def to_features(self):
        """Return the six features in FEATURE_COLUMNS order."""
        return [self.x, self.y, self.z, self.roll, self.pitch, self.yaw]

    @staticmethod
    def from_world(gripper_pose, object_pose, orientation_offset=(0, 0, 0, 1)):
        """Build a GraspPose from world poses of the gripper and the object.

        Each pose is (position, orientation quaternion), as returned by
        get_pose(). The result describes where the gripper is as seen from
        the object, so it doesn't change if both are moved together.
        `orientation_offset` is the gripper's ORIENTATION_OFFSET, removed so
        the orientation is expressed in the grasp frame.
        """
        object_pos, object_orn = object_pose
        gripper_pos, gripper_orn = gripper_pose
        inv_pos, inv_orn = p.invertTransform(object_pos, object_orn)
        rel_pos, rel_orn = p.multiplyTransforms(inv_pos, inv_orn,
                                                gripper_pos, gripper_orn)
        _, inv_offset = p.invertTransform((0, 0, 0), orientation_offset)
        _, rel_orn = p.multiplyTransforms((0, 0, 0), rel_orn,
                                          (0, 0, 0), inv_offset)
        roll, pitch, yaw = p.getEulerFromQuaternion(rel_orn)
        return GraspPose(*rel_pos, roll, pitch, yaw)


@dataclass
class GraspResult:
    """Outcome of one grasp attempt."""
    pose: GraspPose                 # measured at the grasp pose, before closing
    success: bool
    gripper_name: str
    object_name: str
    joint_angles: list = field(default_factory=list)
    contacts_per_finger: list = field(default_factory=list)  # bonus: filled later
    shake_score: float | None = None  # bonus: None = not run, 0.0 = failed, else 0-1

    def to_row(self):
        """Return a dataset row: the six features first, the label last."""
        row = dict(zip(FEATURE_COLUMNS, self.pose.to_features()))
        row[LABEL_COLUMN] = int(self.success)
        return row


class ShakeTest(ABC):
    """Base class for shake tests that score how stable a held grasp is.

    GraspExecutor.execute(..., shake_test=...) calls run() after the hold,
    only for grasps that succeeded.
    """

    @abstractmethod
    def run(self, gripper, obj, position, orientation, step):
        """Shake the held object and return a stability score from 0 to 1.

        `position` / `orientation` are the gripper's hold pose (shake around
        it with gripper.move). `step(n)` advances the simulation n steps, use
        it instead of p.stepSimulation()
        """


class GraspExecutor:
    """Runs grasp attempts in PyBullet.

    Sequence for each attempt: open -> start at the approach pose -> advance
    to the grasp pose -> record the pose -> close -> lift -> hold -> label
    -> (optional) shake.
    Works with any Gripper and any GraspObject.
    """

    def __init__(self, visual=False):
        self.visual = visual
        self._client = p.connect(p.GUI if visual else p.DIRECT)
        if visual:
            p.resetDebugVisualizerCamera(cameraDistance=0.8, cameraYaw=45,
                                         cameraPitch=-25,
                                         cameraTargetPosition=[0, 0, 0.2])

    def execute(self, gripper, obj, pose, shake_test=None): # Reset → place the object → work out where the hand should go and its approach point → load the hand there → open → move in → measure → close → lift → hold 3 s → check whether the cube is still up → return the result.
        """Run one grasp of `obj` eg cube, with `gripper` eg TwoFingerGripper(), at `pose` (a GraspPose
        relative to the object) and return a GraspResult.

        Optional `shake_test` (a ShakeTest) is run after the hold to fill in
        GraspResult.shake_score; leave it out for normal grasps."""
        if self._client is None:
            raise RuntimeError("This GraspExecutor has been closed.")
        self._setup_scene()
        obj.load()
        object_pos, object_orn = obj.get_pose()
        start_z = object_pos[2]

        # Where the gripper should be in the world for this grasp: the pose is
        # relative to the object, and its orientation is in the grasp frame,
        # so apply the gripper's offset to get its model orientation
        grasp_pos, grasp_orn = p.multiplyTransforms(object_pos, object_orn,
                                                    pose.position(),
                                                    pose.quaternion())
        _, grasp_orn = p.multiplyTransforms((0, 0, 0), grasp_orn,
                                            (0, 0, 0), gripper.ORIENTATION_OFFSET) # _ holds position which we don't need
        approach_pos = self._approach_position(gripper, grasp_pos, grasp_orn)

        gripper.load(approach_pos, grasp_orn)
        gripper.start()
        self._add_friction(gripper, obj)

        move_steps = config.seconds_to_steps(config.MOVE_SECONDS)
        close_steps = config.seconds_to_steps(config.CLOSE_SECONDS)

        gripper.preshape()
        gripper.open()
        self._step(close_steps)
        gripper.move(grasp_pos, grasp_orn)
        self._step(move_steps)

        # Features are measured here: at the grasp pose, before closing
        measured_pose = GraspPose.from_world(gripper.get_pose(), obj.get_pose(),
                                             gripper.ORIENTATION_OFFSET)

        gripper.close()
        self._step(close_steps)
        # Joint angles describe the grip itself, so they're read after closing
        joint_angles = gripper.get_joint_angles()

        lift_pos = (grasp_pos[0], grasp_pos[1], grasp_pos[2] + config.LIFT_HEIGHT)
        gripper.move(lift_pos, grasp_orn)
        self._step(move_steps)
        self._step(config.seconds_to_steps(config.HOLD_SECONDS))

        final_z = obj.get_pose()[0][2]
        success = final_z >= start_z + config.SUCCESS_MIN_HEIGHT

        # SHAKE: shake grasps that held; a dropped object scores 0
        shake_score = None
        if shake_test is not None:
            if success:
                shake_score = shake_test.run(gripper, obj, lift_pos, grasp_orn, self._step)
            else:
                shake_score = 0.0

        return GraspResult(pose=measured_pose, success=success,
                           gripper_name=gripper.name,
                           object_name=type(obj).__name__.lower(),
                           joint_angles=joint_angles,
                           shake_score=shake_score)

    def close(self):
        """Disconnect from PyBullet."""
        if self._client is not None:
            p.disconnect(self._client)
            self._client = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _setup_scene(self):
        p.resetSimulation()
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, config.GRAVITY)
        p.setTimeStep(config.TIME_STEP)
        p.loadURDF("plane.urdf")

    @staticmethod
    def _approach_position(gripper, grasp_pos, grasp_orn):
        """Grasp position moved back along the gripper's pointing direction."""
        m = p.getMatrixFromQuaternion(grasp_orn)  # 3x3 rotation, row by row
        ax, ay, az = gripper.POINTING_AXIS
        direction = (m[0] * ax + m[1] * ay + m[2] * az,
                     m[3] * ax + m[4] * ay + m[5] * az,
                     m[6] * ax + m[7] * ay + m[8] * az)
        d = config.APPROACH_DISTANCE
        return tuple(g - d * c for g, c in zip(grasp_pos, direction))

    @staticmethod
    def _add_friction(gripper, obj):
        """Grippier surfaces so objects don't slip (as in the lab code)."""
        p.changeDynamics(obj.body_id, -1, lateralFriction=2.0)
        for link in range(-1, p.getNumJoints(gripper.body_id)):
            p.changeDynamics(gripper.body_id, link, lateralFriction=2.0)

    def _step(self, steps):
        """Advance the simulation; sleep only when watching in the window."""
        for _ in range(steps):
            p.stepSimulation()
            if self.visual:
                time.sleep(config.TIME_STEP)
