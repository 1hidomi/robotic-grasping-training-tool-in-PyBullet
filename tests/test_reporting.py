import pandas as pd
import pytest

from model.reporting import (
    plot_ga_progress,
    plot_grasp_distribution,
    plot_success_rate,
)


def test_reporting_functions_write_png_files(tmp_path):
    data = pd.DataFrame(
        {
            "x": [0.0, 0.1],
            "y": [0.0, 0.1],
            "z": [0.2, 0.3],
            "success": [0, 1],
        }
    )

    paths = [
        plot_success_rate(data, tmp_path / "nested" / "success.png"),
        plot_grasp_distribution(data, tmp_path / "nested" / "positions.png"),
        plot_ga_progress([0.3, 0.7], tmp_path / "nested" / "ga.png"),
    ]

    assert all(path.is_file() and path.read_bytes().startswith(b"\x89PNG") for path in paths)


def test_reporting_rejects_empty_data_and_scores(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        plot_success_rate(pd.DataFrame(columns=["success"]), tmp_path / "empty.png")
    with pytest.raises(ValueError, match="score"):
        plot_ga_progress([], tmp_path / "empty-ga.png")
