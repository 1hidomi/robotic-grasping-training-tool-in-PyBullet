"""Project settings. Units: metres, seconds, radians, newtons."""

from pathlib import Path

# ====== Paths =======
ROOT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = ROOT_DIR / "assets"
DATA_DIR = ROOT_DIR / "data"

# ====== Simulation parameters =======
TIME_STEP = 1 / 240          # seconds per physics step (PyBullet default)
GRAVITY = -9.81              # acceleration towards ground
RANDOM_SEED = 42             # set seed for reproducibility


def seconds_to_steps(seconds: float) -> int:
    """Convert simulated seconds into a number of physics steps."""
    return round(seconds / TIME_STEP)


# ============ Grasp sequence ===============
APPROACH_DISTANCE = 0.10     # how far back the gripper starts
LIFT_HEIGHT = 0.20           # how far to lift the object up
HOLD_SECONDS = 3.5           # number of seconds for success
MOVE_SECONDS = 1.0           # time allowed for each move (approach, advance, lift)
CLOSE_SECONDS = 0.5          # time allowed for the fingers to close

# ============ Success check ================
SUCCESS_MIN_HEIGHT = 0.05    # object must stay at least this far above where it started

# ============= Scene =============
OBJECT_START_POSITION = (0.0, 0.0, 0.03)   
GRIPPER_START_POSITION = (0.0, 0.0, 0.5)    
GRIPPER_MAX_FORCE = 50.0                    # max force to move gripper's body around

# ============= Sampler parameters =============
import math
# Gene range (radians and metres). The GA uses these too.
AZIMUTH_RANGE = (0.0, 2 * math.pi)                      # compass direction full 0 to 2pi
ELEVATION_RANGE = (math.radians(30), math.radians(90))  # 90 = straight down
DISTANCE_MARGIN = 0.03                                  # distance = REACH ± this
