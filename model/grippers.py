"""Grippers that can be moved around the scene and opened/closed."""

import math
from abc import ABC, abstractmethod

import pybullet as p
import pybullet_data

import config


class Gripper(ABC):
    """Abstract base class for grippers controlled in the PyBullet scene.

    Subclasses provide the model-specific loading, movement, pose, and finger
    controls while sharing the grasp executor's common interface.
    """

    name = "gripper"         # short label stored with each grasp result
    URDF_PATH = None         # set by each subclass
    POINTING_AXIS = (1, 0, 0)  # gripper-local axis the fingers point along
    REACH = 0.0              # metres from the gripper origin to the grasp point
    # Rotation from the "grasp frame" (fingers pointing straight down when
    # roll = pitch = yaw = 0) to this gripper's own model frame. Keeps grasp
    # poses comparable between grippers and away from gimbal lock.
    ORIENTATION_OFFSET = (0.0, 0.0, 0.0, 1.0)  # quaternion; identity = none

    def __init__(self):
        self.body_id = None        # set by load()
        self.constraint_id = None  # set by load()

    def load(self, position, orientation):
        """Load the gripper at a position (x, y, z) and orientation (quaternion).

        A fixed constraint holds it in place, so it floats instead of falling.
        Returns the PyBullet body id.
        """
        # PyBullet returns an integer id for every body it creates
        self.body_id = p.loadURDF(self.URDF_PATH, basePosition=position,
                                  baseOrientation=orientation,
                                  useFixedBase=False)
        self.constraint_id = p.createConstraint(
            parentBodyUniqueId=self.body_id,
            parentLinkIndex=-1,
            childBodyUniqueId=-1,
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0, 0, 0],
            parentFramePosition=[0, 0, 0],
            childFramePosition=position,
            childFrameOrientation=orientation
        )
        return self.body_id

    def move(self, position, orientation):
        """Move the gripper to a position and orientation (quaternion, not rpy).

        The gripper only actually moves while the simulation is stepped.
        """
        self._require_loaded()
        p.changeConstraint(
            self.constraint_id,
            jointChildPivot=position,
            jointChildFrameOrientation=orientation,
            maxForce=config.GRIPPER_MAX_FORCE
        )

    def get_pose(self):
        """Return the gripper's current (position, orientation quaternion)."""
        self._require_loaded()
        return p.getBasePositionAndOrientation(self.body_id)

    def get_joint_angles(self):
        """Return the current angle of every joint, in joint order."""
        self._require_loaded()
        return [p.getJointState(self.body_id, joint)[0]
                for joint in range(p.getNumJoints(self.body_id))]
    
    def get_velocity(self):
        """Return the gripper's linear velocity."""
        self._require_loaded()
        return p.getBaseVelocity(self.body_id)[0]

    def start(self):
        """Put the joints in their starting pose instantly. Call after load().

        Does nothing by default; subclasses override it (e.g. fingers open).
        """

    def preshape(self):
        """Shape the fingers before approaching.

        Does nothing by default; grippers that need it (e.g. the three-finger
        hand) override this.
        """

    @abstractmethod
    def open(self):
        """Start opening the fingers."""

    @abstractmethod
    def close(self):
        """Start closing the fingers."""

    def _require_loaded(self):
        if self.body_id is None:
            raise RuntimeError("Gripper must be loaded before it can be used.")


class TwoFingerGripper(Gripper):
    """PR2 two-finger parallel gripper (pr2_gripper.urdf, built into PyBullet).

    PyBullet finds the model file through
    p.setAdditionalSearchPath(pybullet_data.getDataPath()).
    """
    name = "two_finger_gripper"
    URDF_PATH = "pr2_gripper.urdf"
    POINTING_AXIS = (1, 0, 0)  # the PR2's fingers point along its local x axis
    REACH = 0.31               # origin sits ~0.30 m behind the point between the fingers
    # Pitch the model 90 degrees so its x axis (fingers) points down
    ORIENTATION_OFFSET = p.getQuaternionFromEuler((0, math.pi / 2, 0))

    FINGER_JOINTS = (0, 2)
    OPEN = 0.548
    CLOSED = 0.0
    FINGER_FORCE = 300

    WRIST_RANGE = (0.0, math.pi) 

    def __init__(self):
        super().__init__()

    def start(self):
        """Put the fingers fully open. Call after load()."""
        for joint in self.FINGER_JOINTS:
            # instantly teleports the joint to the angle, no physics
            p.resetJointState(self.body_id, joint, self.OPEN)

    def open(self):
        """Open the gripper fingers."""
        for joint in self.FINGER_JOINTS:
            p.setJointMotorControl2(self.body_id, joint, p.POSITION_CONTROL, targetPosition=self.OPEN, maxVelocity=1, force=self.FINGER_FORCE)

    def close(self):
        """Close the gripper fingers."""
        for joint in self.FINGER_JOINTS:
            p.setJointMotorControl2(self.body_id, joint, p.POSITION_CONTROL, targetPosition=self.CLOSED, maxVelocity=1, force=self.FINGER_FORCE)


class ThreeFingerGripper(Gripper):
    """Schunk SDH three-finger hand (from Lab 1).
    """
    name = "three_finger_gripper"
    URDF_PATH = str(config.ASSETS_DIR / "grippers" / "sdh" / "sdh.urdf")
    POINTING_AXIS = (0, 0, 1)  # the fingers point along gripper's local z axis
    REACH = 0.21               # origin (bottom of the palm) to the grasp point (offset)
    
    ORIENTATION_OFFSET = p.getQuaternionFromEuler((math.pi, 0, 0)) # Point downwards
    WRIST_RANGE = (0.0, 2 * math.pi)  # wrist rotation happens full 360 degrees. (asymmetric)

    SPREAD_JOINTS = (0, 3)     # turn the two fingers sideways; kept at 0
    BASE_JOINTS = (1, 4, 7)    # finger 1, finger 2, thumb
    TIP_JOINTS = (2, 5, 8)
    OPEN = 0.6                 # around 34.4 degrees
    CLOSED = 0.0               # closed
    FINGER_FORCE = 20        
    

    def start(self):
        """Put the fingers fully open. Call after load()."""
        for joint in self.BASE_JOINTS:
            p.resetJointState(self.body_id, joint, -self.OPEN)
        for joint in self.TIP_JOINTS:
            p.resetJointState(self.body_id, joint, self.OPEN)

    def preshape(self):
        """Hold the two fingers facing the thumb."""
        self._drive(self.SPREAD_JOINTS, 0.0)  # maybe optimise this in GA later

    def open(self):
        """Open the fingers."""
        self._move_fingers(self.OPEN)

    def close(self):
        """Close the fingers onto the object."""
        self._move_fingers(self.CLOSED)  

    def _move_fingers(self, angle):
        # fingertips stay parallel and press flat against the object
        self._drive(self.BASE_JOINTS, -angle)
        self._drive(self.TIP_JOINTS, angle)

    def _drive(self, joints, target):
        for joint in joints:
            p.setJointMotorControl2(self.body_id, joint, p.POSITION_CONTROL, targetPosition=target, maxVelocity=2, force=self.FINGER_FORCE)


class PandaGripper(Gripper):
    """Panda robot arm with its parallel-jaw hand, controlled by inverse kinematics."""

    name = "panda_gripper"
    URDF_PATH = "franka_panda/panda.urdf"
    BASE_POSITION = (-0.4, 0.0, 0.0)
    EE_LINK_NAME = "panda_grasptarget"
    POINTING_AXIS = (0, 0, 1)
    REACH = 0.03
    ORIENTATION_OFFSET = p.getQuaternionFromEuler((math.pi, 0, 0))
    WRIST_RANGE = (-math.pi, math.pi)
    ARM_JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
    FINGER_JOINT_NAMES = ("panda_finger_joint1", "panda_finger_joint2")
    HOME_POSITION = (0.0, -0.215, 0.0, -2.35, 0.0, 2.14, 0.785)
    OPEN = 0.04
    CLOSED = 0.0
    FINGER_FORCE = 20
    ARM_FORCE = 87

    def __init__(self):
        super().__init__()
        self.arm_joints = ()
        self.finger_joints = ()
        self.ee_link = None
        self._movable_joints = ()
        self._joint_limits = ()
        self._joint_ranges = ()

    def load(self, position, orientation):
        """Load the fixed-base Panda and position its hand at the approach pose."""
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.body_id = p.loadURDF(
            self.URDF_PATH, basePosition=self.BASE_POSITION, useFixedBase=True
        )
        joint_indices = {}
        link_indices = {}
        joint_info_by_index = {}
        for index in range(p.getNumJoints(self.body_id)):
            info = p.getJointInfo(self.body_id, index)
            joint_info_by_index[index] = info
            joint_indices[info[1].decode()] = index
            link_indices[info[12].decode()] = index

        required_joints = self.ARM_JOINT_NAMES + self.FINGER_JOINT_NAMES
        missing = [name for name in required_joints if name not in joint_indices]
        missing_links = (
            [self.EE_LINK_NAME] if self.EE_LINK_NAME not in link_indices else []
        )
        if missing or missing_links:
            raise RuntimeError(
                "The Panda URDF is missing expected links or joints: "
                + ", ".join(missing + missing_links)
            )

        self.arm_joints = tuple(joint_indices[name] for name in self.ARM_JOINT_NAMES)
        self.finger_joints = tuple(
            joint_indices[name] for name in self.FINGER_JOINT_NAMES
        )
        self.ee_link = link_indices[self.EE_LINK_NAME]
        self._movable_joints = tuple(
            index
            for index in range(p.getNumJoints(self.body_id))
            if joint_info_by_index[index][2] != p.JOINT_FIXED
        )
        self._joint_limits = tuple(
            (joint_info_by_index[index][8], joint_info_by_index[index][9])
            for index in self._movable_joints
        )
        self._joint_ranges = tuple(
            upper - lower for lower, upper in self._joint_limits
        )
        for joint, angle in zip(self.arm_joints, self.HOME_POSITION):
            p.resetJointState(self.body_id, joint, angle)
        targets = self._inverse_kinematics(position, orientation)
        for joint in self.arm_joints:
            p.resetJointState(self.body_id, joint, targets[joint])
        return self.body_id

    def move(self, position, orientation):
        """Command the arm to move its hand to a world pose."""
        self._require_loaded()
        targets = self._inverse_kinematics(position, orientation)
        p.setJointMotorControlArray(
            self.body_id,
            self.arm_joints,
            p.POSITION_CONTROL,
            targetPositions=[targets[joint] for joint in self.arm_joints],
            forces=[self.ARM_FORCE] * len(self.arm_joints),
        )

    def get_pose(self):
        """Return the Panda hand's world position and orientation."""
        self._require_loaded()
        state = p.getLinkState(
            self.body_id, self.ee_link, computeForwardKinematics=True
        )
        return state[4], state[5]

    def get_joint_angles(self):
        """Return the current arm and finger joint angles."""
        self._require_loaded()
        return [
            p.getJointState(self.body_id, joint)[0]
            for joint in self.arm_joints + self.finger_joints
        ]
    
    def get_velocity(self):
        """Return the Panda hand's linear velocity."""
        self._require_loaded()

        state = p.getLinkState(
            self.body_id,
            self.ee_link,
            computeLinkVelocity=True
        )

        return state[6]

    def start(self):
        """Start with the Panda fingers fully open."""
        self._require_loaded()
        for joint in self.finger_joints:
            p.resetJointState(self.body_id, joint, self.OPEN)

    def open(self):
        """Command the Panda fingers to open."""
        self._move_fingers(self.OPEN)

    def close(self):
        """Command the Panda fingers to close."""
        self._move_fingers(self.CLOSED)

    def _inverse_kinematics(self, position, orientation):
        rest_poses = []
        for joint, (lower, upper) in zip(
            self._movable_joints, self._joint_limits
        ):
            current = p.getJointState(self.body_id, joint)[0]
            rest_poses.append(min(max(current, lower), upper))
        values = p.calculateInverseKinematics(
            self.body_id,
            self.ee_link,
            position,
            orientation,
            lowerLimits=[limits[0] for limits in self._joint_limits],
            upperLimits=[limits[1] for limits in self._joint_limits],
            jointRanges=self._joint_ranges,
            restPoses=rest_poses,
            maxNumIterations=100,
            residualThreshold=1e-4,
        )
        if len(values) != len(self._movable_joints):
            raise RuntimeError(
                "The Panda IK solver returned an unexpected joint count."
            )
        return dict(zip(self._movable_joints, values))

    def _move_fingers(self, target):
        self._require_loaded()
        for joint in self.finger_joints:
            p.setJointMotorControl2(
                self.body_id,
                joint,
                p.POSITION_CONTROL,
                targetPosition=target,
                maxVelocity=0.2,
                force=self.FINGER_FORCE,
            )
