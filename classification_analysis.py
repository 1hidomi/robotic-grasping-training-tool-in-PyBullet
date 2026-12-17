"""Generate report figures for all three grasp classifiers.

Place this file in the group-05 repository root, next to config.py.
Run: python3 classification_analysis.py

The core classifier runs at least three stratified random 80/20 splits.
Metrics are averaged over the splits and confusion counts are pooled.
The final model is fitted on all labelled rows. The core evaluator
then tests ten new grasps (five successes and five failures), shared
across all three final models.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import config
from model.classifier import (
    LogisticRegressionClassifier,
    NeuralNetworkClassifier,
    SVMClassifier,
)
from model.data_collection import collect
from model.grippers import PandaGripper, ThreeFingerGripper, TwoFingerGripper
from model.objects import Cube, Cylinder
from model.evaluation import Evaluator
from model.simulation import FEATURE_COLUMNS, LABEL_COLUMN


CLASSIFIERS = (
    ("Logistic regression", "logistic_regression", LogisticRegressionClassifier),
    ("SVM", "svm", SVMClassifier),
    ("Neural network", "neural_network", NeuralNetworkClassifier),
)
GRIPPERS = {
    "two-finger": TwoFingerGripper,
    "three-finger": ThreeFingerGripper,
    "panda": PandaGripper,
}
OBJECTS = {"cube": Cube, "cylinder": Cylinder}
CLASS_NAMES = ["Failure", "Success"]


def load_dataset(args, gripper, obj):
    """Use a supplied CSV or generate a new labelled, balanced dataset."""
    if args.dataset is not None:
        df = pd.read_csv(args.dataset)
    else:
        print(f"Collecting {args.samples} balanced grasps...", flush=True)
        df = collect(gripper, obj, n=args.samples, seed=args.seed)

    columns = FEATURE_COLUMNS + [LABEL_COLUMN]
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")

    df = df.loc[:, columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("The dataset contains missing or non-finite values.")

    if not df[LABEL_COLUMN].isin([0, 1]).all():
        raise ValueError("Success labels must be 0 or 1.")

    counts = df[LABEL_COLUMN].value_counts()
    if len(df) < 10 or len(counts) != 2 or counts.min() < 2:
        raise ValueError("Use at least 10 rows with at least two of each class.")

    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)
    return df


def train_classifiers(df, seed, n_splits):
    """Call the same training implementation used by the app controller."""
    trained = []
    metrics = []
    matrices = []
    split_rows = []

    for name, slug, classifier_class in CLASSIFIERS:
        print(f"Training {name} across {n_splits} splits...", flush=True)
        classifier = classifier_class(df)
        accuracy = classifier.train_repeated(n_splits=n_splits, seed=seed)

        values = classifier.validation_metrics
        metrics.append({
            "Classifier": name,
            "Accuracy": accuracy,
            "Precision": values["precision"],
            "Recall": values["recall"],
            "F1 score": values["f1"],
        })

        for split_number, split in enumerate(classifier.split_metrics, start=1):
            split_rows.append({
                "Classifier": name,
                "Split": split_number,
                **split,
            })

        matrices.append(classifier.get_confusion_matrix())
        trained.append((name, slug, classifier))

    return trained, pd.DataFrame(metrics), matrices, pd.DataFrame(split_rows)


def save_table(df, title, path, subtitle=None):
    """Render a readable PNG table suitable for inserting into a report."""
    height = 0.85 + 0.37 * (len(df) + 1)
    fig = plt.figure(figsize=(9.0, height), facecolor="white")
    ax = fig.add_axes([0.04, 0.10 / height, 0.92, 1 - 0.80 / height])
    ax.axis("off")
    fig.text(0.04, 1 - 0.10 / height, title, fontsize=15,
             fontweight="bold", va="top", color="#183247")

    if subtitle:
        fig.text(0.04, 1 - 0.38 / height, subtitle, fontsize=9.5,
                 va="top", color="#475569")

    table = ax.table(
        cellText=df.to_numpy(),
        colLabels=list(df.columns),
        cellLoc="center",
        colLoc="center",
        bbox=[0, 0, 1, 1]
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d5e1e8")
        cell.set_linewidth(0.7)
        cell.PAD = 0.05

        if row == 0:
            cell.set_facecolor("#24485f")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#f0f5f8" if row % 2 else "white")
            cell.set_text_props(color="#172c3a")
            if col == 0 and df.columns[0] == "Classifier":
                cell.get_text().set_ha("left")

    # Allow room for longer classifier names.
    if df.columns[0] == "Classifier":
        for row in range(len(df) + 1):
            table[row, 0].set_width(0.30)
            for col in range(1, len(df.columns)):
                table[row, col].set_width(0.175)

    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_confusion_matrices(matrices, output_dir, test_count):
    """Plot all classifiers on one shared colour scale, plus individual PNGs."""
    vmax = max(1, max(int(matrix.max()) for matrix in matrices))

    def draw(ax, matrix, name):
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        ax.set_title(name, fontsize=12, fontweight="bold", pad=10)
        ax.set_xticks([0, 1], CLASS_NAMES)
        ax.set_yticks([0, 1], CLASS_NAMES)
        ax.set_xlabel("Predicted outcome")
        ax.set_ylabel("Actual outcome")

        for row in range(2):
            for col in range(2):
                value = int(matrix[row, col])
                ax.text(
                    col, row, str(value),
                    ha="center", va="center",
                    fontsize=16, fontweight="bold",
                    color="white" if value > vmax / 2 else "#183247"
                )

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), layout="constrained")
    for ax, matrix, (name, slug, _) in zip(axes, matrices, CLASSIFIERS):
        draw(ax, matrix, name)

    fig.suptitle(
        f"Pooled held-out predictions across random 80/20 splits (n = {test_count})",
        fontsize=15, fontweight="bold"
    )
    fig.savefig(output_dir / "confusion_matrices.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)

    for matrix, (name, slug, _) in zip(matrices, CLASSIFIERS):
        fig, ax = plt.subplots(figsize=(4.4, 4), layout="constrained")
        draw(ax, matrix, name)
        fig.savefig(output_dir / f"{slug}_confusion_matrix.png",
                    dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)

        pd.DataFrame(
            matrix,
            index=["Actual failure", "Actual success"],
            columns=["Predicted failure", "Predicted success"]
        ).to_csv(output_dir / f"{slug}_confusion_matrix.csv")


def evaluate_unseen(trained, gripper, obj, seed):
    """Use the production evaluator with shared, balanced simulation outcomes."""
    first = Evaluator(trained[0][2], gripper, obj, seed=seed)
    candidates = first.collect_unseen(10)
    print(f"Retained 5 stable and 5 unstable grasps from {first.attempts} attempts.")

    evaluations = {}
    for name, slug, classifier in trained:
        evaluator = Evaluator(classifier, gripper, obj, seed=seed)
        accuracy = evaluator.evaluate(10, candidates=candidates)
        evaluations[slug] = (accuracy, evaluator.results)

    return evaluations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path,
                        help="Optional existing CSV for the selected gripper/object.")
    parser.add_argument("--samples", type=int, default=120,
                        help="Number of balanced training/holdout examples to collect.")
    parser.add_argument("--gripper", choices=GRIPPERS, default="two-finger")
    parser.add_argument("--object", choices=OBJECTS, default="cube")
    parser.add_argument("--splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--evaluation-seed", type=int, default=123)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.dataset is None and (args.samples < 10 or args.samples % 2):
        parser.error("--samples must be even and at least 10.")

    if args.splits < 3:
        parser.error("--splits must be at least 3.")

    if args.seed == args.evaluation_seed:
        parser.error("Use different seeds for data collection and unseen evaluation.")

    output_dir = args.output_dir or (
        config.DATA_DIR / "classification_analysis"
        / f"{args.gripper}_{args.object}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    gripper = GRIPPERS[args.gripper]()
    obj = OBJECTS[args.object]()

    df = load_dataset(args, gripper, obj)
    df.to_csv(output_dir / "dataset_used.csv", index=False)
    trained, metrics, matrices, split_metrics = train_classifiers(
        df, args.seed, args.splits
    )
    split_metrics.to_csv(output_dir / "classification_split_metrics.csv", index=False)

    test_count = len(trained[0][2].test_df)
    train_count = len(trained[0][2].train_df)
    metrics.to_csv(output_dir / "classification_metrics.csv", index=False)

    display_metrics = metrics.copy()
    for column in display_metrics.columns[1:]:
        display_metrics[column] = display_metrics[column].map(
            lambda value: f"{value:.3f}"
        )

    save_table(
        display_metrics,
        "Classifier performance",
        output_dir / "classification_metrics.png",
        f"Mean of {args.splits} random 80/20 splits; train n={train_count}, "
        f"test n={test_count} per split. Positive class: success."
    )
    save_confusion_matrices(matrices, output_dir, test_count * args.splits)

    print("\nMean held-out classification metrics:")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nSimulating 10 new grasp candidates...", flush=True)

    unseen = evaluate_unseen(trained, gripper, obj, args.evaluation_seed)
    for name, slug, _ in trained:
        accuracy, table = unseen[slug]
        table.to_csv(output_dir / f"{slug}_unseen_evaluation.csv", index=False)

        correct = round(accuracy * len(table))
        display_table = table.copy()
        display_table["Elev (degrees)"] = display_table["Elev (degrees)"].map(
            lambda value: f"{value:.2f}"
        )
        save_table(
            display_table,
            f"{name}: evaluation on 10 unseen grasps",
            output_dir / f"{slug}_unseen_evaluation.png",
            f"5 stable, 5 unstable; correct: {correct}/10 ({accuracy:.0%}). "
            f"Evaluation seed: {args.evaluation_seed}."
        )
        print(f"{name}: {correct}/10 correct")

    print(f"\nFigures and CSV files saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
