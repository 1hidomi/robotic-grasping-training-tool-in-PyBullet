import math

import pandas as pd

from model.sampling import GraspSampler, pose_from_spherical
from model.simulation import GraspExecutor

class Evaluator:
    def __init__(self, classifier, gripper, obj, seed=123):
        self.classifier = classifier
        self.gripper = gripper
        self.obj = obj
        self.sampler = GraspSampler(gripper, seed=seed)
        self.results = None
        self.attempts = 0
    
    def collect_unseen(self, n=10):
        """Generate an equal number of fresh lift successes and failures."""
        if n < 10 or n % 2:
            raise ValueError("Evaluate an even number of at least 10 grasps.")

        candidates = []
        counts = {True: 0, False: 0}
        self.attempts = 0
        max_attempts = n * 20

        #Try random grasps until both groups are full
        with GraspExecutor(visual=False) as executor:
            while len(candidates) < n and self.attempts < max_attempts:
                genes = self.sampler.random_genes()
                pose = pose_from_spherical(*genes)
                result = executor.execute(self.gripper, self.obj, pose)
                self.attempts += 1

                #keep equal numbers of successes and failures
                success = bool(result.success)
                if counts[success] < n // 2:
                    candidates.append({
                        "pose": pose,
                        "object": type(self.obj).__name__,
                        "elevation": math.degrees(genes[1]),
                        "success": success,
                    })
                    counts[success] += 1

        if len(candidates) != n:
            raise RuntimeError(
                f"Could not collect {n // 2} stable and {n // 2} unstable "
                f"grasps in {max_attempts} attempts."
            )

        return candidates

    def evaluate(self, n=10, candidates=None):
        if n < 10 or n % 2:
            raise ValueError("Evaluate an even number of at least 10 grasps.")

        #collect grasps if none were supplied
        if candidates is None:
            candidates = self.collect_unseen(n)
        if len(candidates) != n or sum(c["success"] for c in candidates) != n // 2:
            raise ValueError("Use equal numbers of stable and unstable grasps.")

        correct = 0
        rows = []

        #compare each prediction with the simulation result
        for trial, candidate in enumerate(candidates, start=1):
            prediction = self.classifier.predict(candidate["pose"])
            simulated = candidate["success"]
            correct += int(prediction == simulated)

            rows.append({
                "Trial": trial,
                "Object": candidate["object"],
                "Elev (degrees)": round(candidate["elevation"], 2),
                "Predicted": "Success" if prediction else "Failure",
                "Simulated": "Success" if simulated else "Failure",
            })

        #save the results and return the fraction predicted correctly
        self.results = pd.DataFrame(rows)
        return correct / n
