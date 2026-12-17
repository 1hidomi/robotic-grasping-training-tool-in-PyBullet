"""PNG plots used by the desktop application."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import config


def _output_path(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path

def create_reports(grasps, output_dir):
    """Plot a user's saved grasps as PNG."""
    if grasps:
        data = pd.DataFrame(grasps)
        source = "your saved grasps"
    else:
        data = pd.read_csv(config.ASSETS_DIR / "sample" / "sample_dataset.csv")
        source = "the bundled sample dataset (no saved grasps yet)"

    output_dir = Path(output_dir)
    paths = [
        plot_success_rate(data, output_dir / "success_rate.png"),
        plot_grasp_distribution(data, output_dir / "grasp_distribution.png"),
    ]
    return {"source": source, "reports": [str(path) for path in paths]}


def plot_success_rate(data, output_path):
    """Plot the successful and failed grasp counts to a PNG file."""
    if "success" not in data:
        raise ValueError("Grasp data must include a 'success' column.")
    if data.empty:
        raise ValueError("Cannot plot an empty grasp dataset.")

    counts = data["success"].astype(int).value_counts().reindex([0, 1], fill_value=0)
    rates = counts / len(data) * 100
    path = _output_path(output_path)
    fig, axis = plt.subplots()
    axis.bar(["Failure", "Success"], rates.values, color=["#d96b65", "#4b9b78"])
    axis.set(title="Grasp success rate", ylabel="Grasps (%)", ylim=(0, 100))
    fig.tight_layout()
    fig.savefig(path, format="png")
    plt.close(fig)
    return path


def plot_grasp_distribution(data, output_path):
    """Plot grasp positions in 3D, coloured by success label."""
    required = {"x", "y", "z", "success"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Grasp data is missing columns: {', '.join(sorted(missing))}.")
    if data.empty:
        raise ValueError("Cannot plot an empty grasp dataset.")

    path = _output_path(output_path)
    fig = plt.figure()
    axis = fig.add_subplot(111, projection="3d")
    for success, label, color in ((0, "Failure", "#d96b65"), (1, "Success", "#4b9b78")):
        points = data[data["success"].astype(int) == success]
        if not points.empty:
            axis.scatter(points["x"], points["y"], points["z"],
                         label=label, color=color, alpha=0.8)
    axis.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)",
             title="Grasp position distribution")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, format="png")
    plt.close(fig)
    return path


def plot_ga_progress(scores, output_path):
    """Plot the best genetic-algorithm score by generation to a PNG file."""
    scores = list(scores)
    if not scores:
        raise ValueError("At least one GA score is required.")

    path = _output_path(output_path)
    fig, axis = plt.subplots()
    axis.plot(range(1, len(scores) + 1), scores, marker="o", color="#4472a1")
    axis.set(title="Genetic algorithm progress", xlabel="Generation",
             ylabel="Best score")
    axis.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, format="png")
    plt.close(fig)
    return path
