import math
import random
from dataclasses import dataclass
from pathlib import Path

import config
from model.sampling import GraspSampler, pose_from_spherical
from model.simulation import GraspExecutor
from model.shake_test import ProgressiveShakeTest


@dataclass
class Candidate:
    genes: tuple
    score: float
    force: float


class GeneticAlgorithm:

    def __init__(self, gripper, obj, seed=config.RANDOM_SEED):
        self.gripper = gripper
        self.obj = obj
        self.sampler = GraspSampler(gripper, seed=seed)
        self.rng = random.Random(seed)

        #Set the allowed range for each gene
        self.bounds = (
            config.AZIMUTH_RANGE,
            config.ELEVATION_RANGE,
            (
                gripper.REACH - config.DISTANCE_MARGIN,
                gripper.REACH + config.DISTANCE_MARGIN
            ),
            gripper.WRIST_RANGE
        )

        #set how much each gene can change
        self.mutation_std = (
            math.radians(5),
            math.radians(5),
            0.005,
            math.radians(5)
        )

    def evaluate(self, genes, executor):
        """Decode and shake test one candidate."""

        #Turn the genes into a pose and test the grip
        pose = pose_from_spherical(*genes)
        shake = ProgressiveShakeTest()

        result = executor.execute(
            self.gripper,
            self.obj,
            pose,
            shake_test=shake
        )

        return Candidate(
            genes,
            result.shake_score,
            shake.force_newtons
        )

    def select_parent(self, population, random_chance=0):
        """Tournament selection with optional random selection."""

        if random_chance > 0 and self.rng.random() < random_chance:
            return self.rng.choice(population)

        #Pick the best of three random candidates
        competitors = self.rng.sample(population, 3)

        return max(
            competitors,
            key=lambda c: (c.score, c.force)
        )

    def crossover(self, parent_a, parent_b):
        """Produce three weighted-average children."""

        #mix the parents in three different proportions
        return [
            tuple(
                w * a + (1 - w) * b
                for a, b in zip(parent_a, parent_b)
            )
            for w in (0.25, 0.5, 0.75)
        ]

    def mutate(self, genes):
        """Apply Gaussian noise and clip genes to their bounds."""

        mutated = []

        #Change each gene and keep it within its limits
        for gene, sigma, (lo, hi) in zip(
            genes, self.mutation_std, self.bounds
        ):
            value = gene + self.rng.gauss(0, sigma)
            mutated.append(max(lo, min(hi, value)))

        return tuple(mutated)

    def run(self, population_size=20, generations=12, annealing=False):

        if population_size < 5 or generations < 1:
            raise ValueError(
                "Use at least 5 candidates and 1 generation."
            )

        best_poses = []
        best_scores = []
        best_forces = []
        best_genes = []
        evaluations = 0

        with GraspExecutor(visual=False) as executor:

            #Test the first set of random grasps
            population = [
                self.evaluate(
                    self.sampler.random_genes(), executor
                )
                for _ in range(population_size)
            ]

            evaluations += population_size

            for generation in range(generations):

                #Sort grasps by score and force
                population.sort(
                    key=lambda c: (c.score, c.force),
                    reverse=True
                )

                best = population[0]

                #save the best grasp from this generation
                best_poses.append(
                    tuple(
                        pose_from_spherical(
                            *best.genes
                        ).to_features()
                    )
                )

                best_scores.append(best.score)
                best_forces.append(best.force)
                best_genes.append(best.genes)

                if generation == generations - 1:
                    break

                #reduce random parent selection over time
                random_chance = 0.0

                if annealing:
                    progress = generation / max(1, generations - 2)
                    random_chance = 0.5 - 0.45 * progress

                #keep the best two grasps
                next_population = population[:2]

                while len(next_population) < population_size:

                    parent_a = self.select_parent(
                        population, random_chance
                    )

                    #choose a different candidate for the second parent
                    eligible = [
                        c for c in population if c is not parent_a
                    ]

                    parent_b = self.select_parent(
                        eligible, random_chance
                    )

                    children = self.crossover(
                        parent_a.genes,
                        parent_b.genes
                    )

                    for child in children:

                        if len(next_population) == population_size:
                            break

                        #Change and test each child
                        child = self.mutate(child)

                        next_population.append(
                            self.evaluate(child, executor)
                        )

                        evaluations += 1

                population = next_population

        return {
            "best_poses": best_poses,
            "best_score_per_gen": best_scores,
            "best_force_per_gen": best_forces,
            "best_genes_per_gen": best_genes,
            "evaluations": evaluations
        }


def run_ga(
    gripper, obj, population_size=20,
    generations=12, seed=config.RANDOM_SEED,
    annealing=False
):
    return GeneticAlgorithm(gripper, obj, seed).run(
        population_size, generations, annealing
    )


def run_ga_restarts(
    gripper, obj, runs=5, population_size=20, generations=12,
    seed=config.RANDOM_SEED, annealing=False, output_path=None,
    verbose=False
):
    """Run independent GAs and save the strongest measured grasp."""
    if runs < 1:
        raise ValueError("Run the genetic algorithm at least once.")

    path = (
        Path(output_path) if output_path is not None
        else config.DATA_DIR / "ga_best.txt"
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    best_result = None
    best_force = -1.0
    best_seed = None
    summaries = []

    for index in range(runs):
        run_seed = seed + index

        result = run_ga(
            gripper, obj, population_size=population_size,
            generations=generations, seed=run_seed,
            annealing=annealing
        )

        force = result["best_force_per_gen"][-1]
        score = result["best_score_per_gen"][-1]

        summaries.append({
            "seed": run_seed,
            "force": force,
            "score": score,
            "evaluations": result["evaluations"]
        })

        if force > best_force:
            best_result = result
            best_force = force
            best_seed = run_seed

        #save progress after every completed run
        lines = [
            f"Best force survived: {best_force:.6f} N",
            f"Best seed: {best_seed}",
            f"Best normalized score: {best_result['best_score_per_gen'][-1]:.6f}",
            f"Gripper: {gripper.name}",
            f"Object: {type(obj).__name__}",
            f"Best genes (azimuth, elevation, distance, wrist): {best_result['best_genes_per_gen'][-1]}",
            f"Best pose (x, y, z, roll, pitch, yaw): {best_result['best_poses'][-1]}",
            f"Annealing-inspired selection: {annealing}",
            f"Completed runs: {len(summaries)}/{runs}",
            f"Total simulations: {sum(item['evaluations'] for item in summaries)}",
            "",
            "Results by seed:"
        ]
        for item in summaries:
            lines.append(
                f"Seed {item['seed']}: {item['force']:.6f} N "
                f"(score {item['score']:.6f})"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        if verbose:
            print(
                f"Run {index + 1}/{runs}, seed {run_seed}: "
                f"{force:.3f} N | overall best: {best_force:.3f} N",
                flush=True
            )

    return {
        **best_result,
        "best_seed": best_seed,
        "best_force_newtons": best_force,
        "run_summaries": summaries,
        "total_evaluations": sum(item["evaluations"] for item in summaries),
        "output_path": str(path)
    }


if __name__ == "__main__":
    import argparse
    from model.grippers import TwoFingerGripper
    from model.objects import Cube

    parser = argparse.ArgumentParser(
        description="Run independent grasp optimizations and save the best."
    )
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--population-size", type=int, default=20)
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--annealing", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    result = run_ga_restarts(
        TwoFingerGripper(), Cube(),
        runs=args.runs,
        population_size=args.population_size,
        generations=args.generations,
        seed=args.seed,
        annealing=args.annealing,
        output_path=args.output,
        verbose=True
    )

    print(f"Best force: {result['best_force_newtons']:.3f} N")
    print(f"Saved to {result['output_path']}")
