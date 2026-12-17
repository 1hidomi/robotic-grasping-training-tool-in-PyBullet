"""Objects the grippers try to grasp."""

from abc import ABC, abstractmethod

import pybullet as p

import config


class GraspObject(ABC):
    """Abstract base class for any object that can be loaded and grasped.

    Holds everything all objects share (model file, position, orientation,
    scale, PyBullet body id). Each shape subclass must say how tall it is.
    """

    def __init__(self, urdf_path, position=config.OBJECT_START_POSITION,
                 orientation=(0, 0, 0), scale=1.0):
        self.urdf_path = urdf_path
        self.position = position
        self.orientation = p.getQuaternionFromEuler(orientation)
        self.scale = scale
        self.body_id = None  # set by load()

    def load(self):
        """Load the object into the PyBullet scene and return its body id."""
        self.body_id = p.loadURDF(str(self.urdf_path), self.position,
                                  self.orientation, globalScaling=self.scale)
        return self.body_id

    def get_pose(self):
        """Return the object's current (position, orientation quaternion)."""
        if self.body_id is None:
            raise RuntimeError("Object must be loaded before reading its pose.")
        return p.getBasePositionAndOrientation(self.body_id)

    @property
    @abstractmethod
    def half_height(self):
        """Half the object's height in metres (depends on shape and scale)."""


class Cube(GraspObject):
    """Small cube (cube_small.urdf from the labs)."""

    URDF_PATH = config.ASSETS_DIR / "objects" / "cube_small.urdf"
    # Edge length in metres at scale 1. The URDF's collision box (what the
    # physics uses) is 0.06, even though its visual mesh is drawn at 0.05.
    SIZE = 0.06

    def __init__(self, position=config.OBJECT_START_POSITION, scale=1.0):
        super().__init__(self.URDF_PATH, position, scale=scale)

    @property
    def half_height(self):
        return self.SIZE / 2 * self.scale


class Cylinder(GraspObject):
    """Cylinder from the project's shared objects asset."""

    URDF_PATH = config.ASSETS_DIR / "objects" / "cylinder.urdf"
    HEIGHT = 0.15

    def __init__(self, position=None, scale=1.0):
        if position is None:
            position = (
                config.OBJECT_START_POSITION[0],
                config.OBJECT_START_POSITION[1],
                self.HEIGHT / 2 * scale,
            )
        super().__init__(self.URDF_PATH, position, scale=scale)

    @property
    def half_height(self):
        return self.HEIGHT / 2 * self.scale
