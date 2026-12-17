import math
from collections import deque

import pybullet as p
import config
from model.simulation import ShakeTest


class ProgressiveShakeTest(ShakeTest):

    FORCE_LIMIT = 40.0
    COMMAND_FORCE_LIMIT = 60.0
    FORCE_STEP = 5.0
    FREQUENCY = 8.0
    SECONDS = 1.0

    SLIP_LIMIT = 0.01
    SLIP_STEPS = 10
    ACCEL_WINDOW = 4

    SHAKE_MOUNT_FORCE = 400.0

    def __init__(self, verbose=False):
        self.verbose = verbose
        self.force_newtons = 0.0
        self.slipped = False

    @staticmethod
    def relative_position(gripper, obj):
        inv_pos, inv_orn = p.invertTransform(
            *gripper.get_pose()
        )

        relative_pos, _ = p.multiplyTransforms(
            inv_pos, inv_orn, *obj.get_pose()
        )

        return relative_pos

    def run(self, gripper, obj, position, orientation, step):

        self.force_newtons = 0.0
        self.slipped = False

        mass = p.getDynamicsInfo(obj.body_id, -1)[0]
        initial = self.relative_position(gripper, obj)

        omega = 2 * math.pi * self.FREQUENCY
        steps = config.seconds_to_steps(self.SECONDS)
        stages = int(self.COMMAND_FORCE_LIMIT / self.FORCE_STEP)

        stable_forces = [0.0, 0.0]
        slip_steps = 0

        try:
            for stage in range(1, stages + 1):

                target_force = stage * self.FORCE_STEP

                # Calculate displacement amplitude from F = mw^2A
                amplitude = target_force / (mass * omega**2)

                if self.verbose:
                    print(f"Testing {target_force:.1f} N", flush=True)

                for axis in (0, 1):

                    velocities = deque(
                        [gripper.get_velocity()],
                        maxlen=self.ACCEL_WINDOW + 1
                    )

                    for i in range(steps):
                        t = (i + 1) * config.TIME_STEP

                        # Smoothly start and finish each shake.
                        envelope = math.sin(
                            math.pi * t / self.SECONDS
                        )**2

                        offset = amplitude * math.sin(omega * t) * envelope

                        target = list(position)
                        target[axis] += offset

                        gripper.move(target, orientation)

                        # Give the simulated mount enough force to shake
                        if gripper.constraint_id is not None:
                            p.changeConstraint(
                                gripper.constraint_id,
                                maxForce=self.SHAKE_MOUNT_FORCE
                            )

                        step(1)

                        # Measure actual velocity and acceleration
                        velocities.append(
                            gripper.get_velocity()
                        )

                        slip = math.dist(
                            initial,
                            self.relative_position(gripper, obj)
                        )

                        if slip > self.SLIP_LIMIT:
                            slip_steps += 1

                        else:
                            slip_steps = 0

                            if len(velocities) == self.ACCEL_WINDOW + 1:
                                delta_v = abs(
                                    velocities[-1][axis]
                                    - velocities[0][axis]
                                )

                                delta_t = (
                                    self.ACCEL_WINDOW
                                    * config.TIME_STEP
                                )

                                acceleration = delta_v / delta_t
                                force = mass * acceleration

                                stable_forces[axis] = max(
                                    stable_forces[axis], force
                                )

                        # Use the weaker horizontal direction
                        self.force_newtons = min(stable_forces)

                        if slip_steps >= self.SLIP_STEPS:
                            self.slipped = True
                            return min(
                                self.force_newtons / self.FORCE_LIMIT,
                                1.0
                            )

            return min(self.force_newtons / self.FORCE_LIMIT, 1.0)

        finally:
            # Restore the original holding target and mount force
            gripper.move(position, orientation)