"""
Get metrics from test-training-model.py
"""

import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.stats import mannwhitneyu, wasserstein_distance
from sklearn.metrics import r2_score, root_mean_squared_error
from xarray import Dataset

from mvswm.utils.colours import BLACK, BLUE, GREEN, RED

COMPONENTS: tuple[str, ...] = ("|B|", "Br", "Bt", "Bn")

COLOURS: dict[str, str] = {
    "|B|": BLACK,
    "Br": RED,
    "Bt": GREEN,
    "Bn": BLUE,
}


def main() -> None:

    check_arguments()

    # The inputs and outputs of each model run are saved to a netcdf file with a group for each chunk.
    model_outputs: list[Dataset] = load_model_outputs(path=Path(sys.argv[1]))

    print(
        f"Loaded {len(model_outputs)} chunks. Min index: 0, max index: {len(model_outputs) - 1}"
    )

    dataset_metrics = defaultdict(list)

    for dataset in model_outputs:

        train_times = dataset["UTC Train"].values
        test_times = dataset["UTC Test"].values

        # We want to evalulate metrics on a gap by gap basis.
        # Thus, we first need to identify the gaps.
        time_diffs = np.diff(test_times)

        # Jumps occur where the time difference is larger than the median difference.
        # We add one (and insert 0 at the start) so that jump indices mark the start of a test.
        end_indices = np.where(time_diffs > np.median(time_diffs))[0]
        start_indices = end_indices + 1
        start_indices = np.insert(start_indices, 0, 0)

        train_data_vars = [f"{c} [nT] Train" for c in COMPONENTS]
        test_data_vars = [f"{c} [nT] Test" for c in COMPONENTS]
        model_vars = [f"{c} [nT] Model" for c in COMPONENTS] + [
            f"Var({c} [nT] Model)" for c in COMPONENTS
        ]
        li_vars = [f"{c} [nT] LI" for c in COMPONENTS]

        for start_index, end_index in zip(start_indices, end_indices):

            _data_subset = dataset[test_data_vars].isel(
                {"UTC Test": slice(start_index, end_index + 1)}
            )

            _model_subset = dataset[model_vars].sel(
                {"UTC Model": _data_subset["UTC Test"].values}
            )

            # Put the Model data on the Test axis so everything aligns
            _model_subset = _model_subset.rename({"UTC Model": "UTC Test"})

            # We need to pull out the data before and after the test interval to determine the linear interpolation.
            interval_start = test_times[start_index]
            interval_end = test_times[end_index]

            # Last train sample strictly before the interval, first strictly after it
            index_before = np.searchsorted(train_times, interval_start, side="left") - 1
            index_after = np.searchsorted(train_times, interval_end, side="right")

            points_before = dataset[train_data_vars].isel({"UTC Train": [index_before]})
            points_after = dataset[train_data_vars].isel({"UTC Train": [index_after]})

            li_anchors = xr.concat([points_before, points_after], dim="UTC Train")

            interval_times = test_times[start_index : end_index + 1]
            _li_subset = li_anchors.interp(
                {"UTC Train": interval_times}, method="linear"
            )
            _li_subset = _li_subset.rename({"UTC Train": "UTC Test"})

            _li_subset = _li_subset.rename(dict(zip(train_data_vars, li_vars)))

            subset = xr.merge([_data_subset, _model_subset, _li_subset])

            for c in COMPONENTS:
                ########
                # RMSE #
                ########
                # Root mean squared error, scalled by mean |B| for the interval.

                # Model
                dataset_metrics[f"RMSE(Model {c})"].append(
                    root_mean_squared_error(
                        subset[f"{c} [nT] Test"], subset[f"{c} [nT] Model"]
                    )
                    / np.mean(subset["|B| [nT] Test"].values)
                )

                # Linear Interpolation
                dataset_metrics[f"RMSE(LI {c})"].append(
                    root_mean_squared_error(
                        subset[f"{c} [nT] Test"], subset[f"{c} [nT] LI"]
                    )
                    / np.mean(subset["|B| [nT] Test"].values)
                )

                ######
                # R2 #
                ######
                # Correlation coefficient

                # Model
                dataset_metrics[f"R2(Model {c})"].append(
                    r2_score(subset[f"{c} [nT] Test"], subset[f"{c} [nT] Model"])
                )

                # Linear Interpolation
                dataset_metrics[f"R2(LI {c})"].append(
                    r2_score(subset[f"{c} [nT] Test"], subset[f"{c} [nT] LI"])
                )

                #######################
                # Difference of means #
                #######################
                # Absolute difference between the mean of the model and the data.
                # Scalled by mean |B| for the interval.
                # Shorthand: ME - Mean Error

                # Model
                dataset_metrics[f"ME(Model {c})"].append(
                    np.abs(
                        np.mean(subset[f"{c} [nT] Test"].values)
                        - np.mean(subset[f"{c} [nT] Model"].values)
                    )
                    / np.mean(subset["|B| [nT] Test"].values)
                )

                # Linear Interpolation
                dataset_metrics[f"ME(LI {c})"].append(
                    np.abs(
                        np.mean(subset[f"{c} [nT] Test"].values)
                        - np.mean(subset[f"{c} [nT] LI"].values)
                    )
                    / np.mean(subset["|B| [nT] Test"].values)
                )

    metrics = ["RMSE", "R2", "ME"]
    metric_bin_edges: tuple[list[float], ...] = (
        np.arange(0, 1 + 0.05, 0.05).tolist(),  # RMSE
        np.arange(-1, 1 + 0.1, 0.1).tolist(),  # R2
        np.arange(0, 1 + 0.05, 0.05).tolist(),  # ME
    )

    fig, axes = plt.subplots(len(metrics), 3, layout="constrained")

    for i in range(len(metrics)):

        for j, c in enumerate(COMPONENTS):
            hist_params = {
                "histtype": "step",
                "lw": 3,
                "color": COLOURS[c],
                "label": c,
                "zorder": 5 - j,
            }

            a = dataset_metrics[f"{metrics[i]}(Model {c})"]
            b = dataset_metrics[f"{metrics[i]}(LI {c})"]
            model_hist, *_ = axes[i, 0].hist(a, bins=metric_bin_edges[i], **hist_params)
            li_hist, *_ = axes[i, 1].hist(b, bins=metric_bin_edges[i], **hist_params)

            u, p = mannwhitneyu(a, b, alternative="two-sided")
            auc = u / (len(a) * len(b))
            separation = 2 * auc - 1  # Shift to symmetric

            # Bootstrap with replacement to get confidence interval
            rng = np.random.default_rng(0)
            bootstrapped_auc = np.array(
                [
                    mannwhitneyu(rng.choice(a, len(a)), rng.choice(b, len(b))).statistic
                    / (len(a) * len(b))
                    for _ in range(1000)
                ]
            )  # n_bootstraps

            bootstrapped_separations = 2 * bootstrapped_auc - 1

            # 95%
            ci = np.percentile(bootstrapped_separations, [5, 95])

            # print(separation, ci, p)

            axes[i, 2].hist(
                bootstrapped_separations, bins=np.linspace(-1, 1, 50), **hist_params
            )

        axes[i, 0].set_xlabel(metrics[i])
        axes[i, 1].set_xlabel(metrics[i])

        axes[i, 2].axvline(0, color="grey", ls="dotted", lw=3, zorder=10)

    [ax.set_ylabel("N Artificial Gaps") for ax in axes[:, 0]]
    [ax.set_ylabel("N Bootstraps") for ax in axes[:, 2]]

    axes[0, 0].set_title("Model (a)")
    axes[0, 1].set_title("Baseline (b)")
    axes[0, 2].set_title("Separation")

    axes[0, 2].text(
        0.95,
        0.5,
        "Positive values\n(a) more likely greater than (b)",
        va="center",
        ha="right",
        rotation=90,
        transform=axes[0, 2].transAxes,
    )
    axes[0, 2].text(
        0.05,
        0.5,
        "Negative values\n(a) more likely less than (b)",
        va="center",
        ha="left",
        rotation=90,
        transform=axes[0, 2].transAxes,
    )

    axes[0, 1].legend()

    plt.show()


def load_model_outputs(path: Path) -> list[Dataset]:

    model_groups = xr.open_groups(path)

    model_outputs: list[Dataset] = []
    for chunk_id, data in model_groups.items():
        model_outputs.append(data)

    # First chunk is always empty:
    model_outputs = model_outputs[1:]

    return model_outputs


def check_arguments() -> None:
    # First is the file name, second is the data path.
    if len(sys.argv) != 2:
        raise ValueError(
            "Unknown commmand. \n\nUSAGE: python plot-model-outputs.py data-file.nc"
        )


if __name__ == "__main__":
    main()
