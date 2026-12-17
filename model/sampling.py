"""Contains pose_from_spherical() which converts spherical coordinates to a GraspPose, and GraspSampler, which generates grasp poses as a sphere around the object."""

import math
import random

import pybullet as p

import config
from model.simulation import GraspPose

def pose_from_spherical(azimuth, elevation, distance, wrist):
    """Turn the spherical coordinates (azimuth, elevation, distance) plus wrist twist angle genes into a GraspPose.

    The gripper sits `distance` from the object's centre, in the direction
    given by azimuth and elevation, with its fingers pointing at the object
    and twisted by `wrist` (imagine the rotation of your wrist when you turn a knob).

    Gripper is always pointing towards the object.
    """
    x = distance * math.cos(elevation) * math.cos(azimuth)
    y = distance * math.cos(elevation) * math.sin(azimuth)
    z = distance * math.sin(elevation)

    twist = p.getQuaternionFromEuler((0, 0, wrist))
    tilt = p.getQuaternionFromEuler((0, math.pi / 2 - elevation, 0))
    turn = p.getQuaternionFromEuler((0, 0, azimuth))

    _, q = p.multiplyTransforms((0, 0, 0), turn, (0, 0, 0), tilt)
    _, q = p.multiplyTransforms((0, 0, 0), q, (0, 0, 0), twist)

    roll, pitch, yaw = p.getEulerFromQuaternion(q)
    return GraspPose(x, y, z, roll, pitch, yaw)



class GraspSampler:
    """Random grasp poses on a sphere around the object."""

    def __init__(self, gripper, seed=config.RANDOM_SEED):
        self.gripper = gripper
        self.reach = gripper.REACH
        self._rng = random.Random(seed)  # own seed, so results repeat

    def random_genes(self):
        """Return random (azimuth, elevation, distance, wrist) within the bounds."""
        return (
            self._rng.uniform(*config.AZIMUTH_RANGE),
            self._rng.uniform(*config.ELEVATION_RANGE),
            self._rng.uniform(self.reach - config.DISTANCE_MARGIN,
                              self.reach + config.DISTANCE_MARGIN),
            self._rng.uniform(*self.gripper.WRIST_RANGE),
        )

    def sample(self, n):
        """Return n random GraspPoses."""
        return [pose_from_spherical(*self.random_genes()) for _ in range(n)]