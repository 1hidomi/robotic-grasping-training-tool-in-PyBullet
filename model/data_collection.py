"""collecting a dataset of grasp attempts. 50/50 success and failure split"""

import pandas as pd

import config
from model.sampling import GraspSampler, pose_from_spherical
from model.simulation import FEATURE_COLUMNS, LABEL_COLUMN, GraspExecutor

def collect(gripper, obj, n=120, seed=config.RANDOM_SEED):
    """Run sampled grasps until there are n/2 successes and n/2 failures.

    Returns a shuffled DataFrame with columns x, y, z, roll, pitch, yaw,
    success. Raises RuntimeError if it can't balance the classes in time.
    """
    if (n < 2) or (n % 2):
        raise ValueError("n must be an even number of at least 2.")
    per_class = n // 2
    max_attempts = n * 20                  # give up eventually maybe move to config later
    sampler = GraspSampler(gripper, seed)
    rows = {True: [], False: []}           # keep track of successes and failures
    attempts = 0

    with GraspExecutor() as executor:      # pybullet direct mode no window
        while (len(rows[True]) < per_class or len(rows[False]) < per_class) and (attempts < max_attempts):
            pose = pose_from_spherical(*sampler.random_genes())
            result = executor.execute(gripper, obj, pose)
            attempts += 1
            # Only keep it if that class still needs more data
            if len(rows[result.success]) < per_class:
                rows[result.success].append(result.to_row())

    if (len(rows[True]) < per_class) or (len(rows[False]) < per_class):
        raise RuntimeError(
            f"Couldn't balance the dataset in {max_attempts} attempts "
            f"({len(rows[True])} successes, {len(rows[False])} failures).")

    df = pd.DataFrame(rows[True] + rows[False], columns=FEATURE_COLUMNS + [LABEL_COLUMN])
    # Shuffle so successes and failures are randomised for the classifier
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)

def save(df, filename="dataset.csv"):
    """Save the dataset as a CSV in the data folder and return its path."""
    config.DATA_DIR.mkdir(exist_ok=True)   # create "data/" if it isn't there
    path = config.DATA_DIR / filename
    df.to_csv(path, index=False)           # index=False: no extra number column
    return path

