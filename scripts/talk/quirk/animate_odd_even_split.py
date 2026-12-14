## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from pathlib import Path

## third-party
import numpy

from numpy import typing as numpy_typing

## personal
from jormi.ww_io import manage_io
from jormi.ww_plots import (
    annotate_panel,
    manage_figure,
    style_figure,
)
from jormi.ww_types import box_positions

## local
from local_helpers import paper_style

##
## === DATA STRUCTURES
##


@dataclass(frozen=True)
class PressureSnapshot:
    sim_time: float
    pressure: numpy_typing.NDArray[numpy.floating]


##
## === CONSTANTS
##

## inputs and outputs
ROOT_DIR: Path = Path(__file__).parents[3]
DATASET_DIR: Path = ROOT_DIR / "datasets/talk/quirk"
FIGURE_DIR: Path = ROOT_DIR / "figures/talk/quirk"

## the post-shock pressure range shown in the paper figure
AXIS_Y_RANGE: tuple[float, float] = (24.4, 28.5)

##
## === HELPER FUNCTIONS
##


def load_pressure_series(
    *,
    extracted_dir: Path,
) -> list[PressureSnapshot]:
    """Load every pressure slice in `extracted_dir`, ordered by simulation time."""
    slice_paths = sorted(extracted_dir.glob("pressure-slice=x_2-index=*.npz"))
    if not slice_paths:
        raise FileNotFoundError(f"no pressure slices found in: {extracted_dir}.")
    pressure_series = []
    for _slice_path in slice_paths:
        with numpy.load(_slice_path) as data:
            pressure_series.append(
                PressureSnapshot(
                    sim_time=float(data["sim_time"]),
                    pressure=data["sarray_2d"],
                ),
            )
    return sorted(pressure_series, key=lambda _snapshot: _snapshot.sim_time)


def find_nearest_snapshot(
    *,
    pressure_series: list[PressureSnapshot],
    target_time: float,
) -> PressureSnapshot:
    sim_times = numpy.array([_snapshot.sim_time for _snapshot in pressure_series])
    return pressure_series[int(numpy.argmin(numpy.abs(sim_times - target_time)))]


##
## === PANEL FUNCTIONS
##


## copied from `scripts/problems/quirk/plot_odd_even_split.py` on `main`
def plot_even_odd_profiles(
    *,
    panel: manage_figure.Panel,
    snapshot: PressureSnapshot,
    color: annotate_panel.ColorType,
    zorder: int,
) -> None:
    even_row_index = 0
    odd_row_index = 1
    num_cells = snapshot.pressure.shape[0]
    x_0 = (numpy.arange(num_cells) + 0.5) / num_cells
    panel.plot(
        x_0,
        snapshot.pressure[:, even_row_index],
        color=color,
        linestyle="-",
        zorder=zorder,
    )
    panel.plot(
        x_0,
        snapshot.pressure[:, odd_row_index],
        color=color,
        linestyle="--",
        zorder=zorder,
    )


## copied from `scripts/problems/quirk/plot_odd_even_split.py` on `main`
def add_shock_direction_arrow(
    *,
    panel: manage_figure.Panel,
) -> None:
    figure_params = style_figure.get_figure_params()
    arrow_y_fraction = 0.68
    arrow_start_x_fraction = 0.58
    arrow_end_x_fraction = 0.85
    panel.annotate(
        text="",
        xy=(arrow_end_x_fraction, arrow_y_fraction),
        xytext=(arrow_start_x_fraction, arrow_y_fraction),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops={
            "arrowstyle": "-|>",
            "color": "black",
            "linewidth": figure_params.artist_params.line_width_pt,
            "mutation_scale": figure_params.text_size_params.annotation_size_pt,
            "shrinkA": 0.0,
            "shrinkB": 0.0,
        },
    )
    panel.annotate(
        text="shock",
        xy=(arrow_start_x_fraction, arrow_y_fraction),
        xycoords="axes fraction",
        xytext=(-6.0, 0.0),
        textcoords="offset points",
        horizontalalignment="right",
        verticalalignment="center",
        color="black",
        fontsize=figure_params.text_size_params.legend_size_pt,
    )


## copied from `scripts/problems/quirk/plot_odd_even_split.py` on `main`
def add_legends(
    *,
    panel: manage_figure.Panel,
) -> None:
    annotate_panel.add_custom_legend(
        panel=panel,
        artists=["-", "--"],
        labels=["even row", "odd row"],
        colors=["black", "black"],
        anchor_point_fraction=(0.0, 0.0),
        anchor_at_corner=box_positions.Positions.Corner.BottomLeft,
    )
    annotate_panel.add_custom_legend(
        panel=panel,
        artists=["o", "o"],
        labels=["carbuncle phenomenon", "corrected shock-anisotropy"],
        colors=["red", "blue"],
        anchor_point_fraction=(0.025, 0.975),
        anchor_at_corner=box_positions.Positions.Corner.TopLeft,
    )


def plot_frame(
    *,
    panel: manage_figure.Panel,
    uncorrected_snapshot: PressureSnapshot,
    corrected_snapshot: PressureSnapshot,
) -> None:
    plot_even_odd_profiles(
        panel=panel,
        snapshot=uncorrected_snapshot,
        color="red",
        zorder=2,
    )
    plot_even_odd_profiles(
        panel=panel,
        snapshot=corrected_snapshot,
        color="blue",
        zorder=3,
    )
    add_shock_direction_arrow(panel=panel)
    add_legends(panel=panel)
    panel.set_ylabel(r"$p$", labelpad=10.0)
    panel.set_xlabel(r"$x_0$")
    panel.set_ylim(AXIS_Y_RANGE)
    annotate_panel.add_text(
        panel=panel,
        x_pos_fraction=0.085,
        y_pos_fraction=0.35,
        label=rf"$t = {uncorrected_snapshot.sim_time:.2f}$",
        x_alignment=box_positions.Positions.Side.Left,
        y_alignment=box_positions.Positions.Side.Top,
        text_size_pt=style_figure.get_figure_params().text_size_params.axis_label_size_pt,
    )


##
## === PROGRAM MAIN
##


def main() -> None:
    paper_style.setup_plotting_script()
    frames_dir = FIGURE_DIR / "frames"
    manage_io.create_directory(
        directory=frames_dir,
        verbose=False,
    )
    uncorrected_series = load_pressure_series(
        extracted_dir=DATASET_DIR / "128-no-carbuncle-fix" / "extracted",
    )
    corrected_series = load_pressure_series(
        extracted_dir=DATASET_DIR / "128-carbuncle-fix" / "extracted",
    )
    for _frame_index, _uncorrected_snapshot in enumerate(uncorrected_series):
        corrected_snapshot = find_nearest_snapshot(
            pressure_series=corrected_series,
            target_time=_uncorrected_snapshot.sim_time,
        )
        figure, panel = manage_figure.create_figure(
            panel_aspect_ratio=6.0 / 5.0,
            figure_layout=style_figure.FigureLayout(
                figure_width=paper_style.column_width(fraction=1.0),
            ),
        )
        plot_frame(
            panel=panel,
            uncorrected_snapshot=_uncorrected_snapshot,
            corrected_snapshot=corrected_snapshot,
        )
        manage_figure.save_figure(
            figure=figure,
            figure_path=frames_dir / f"frame_{_frame_index:04d}.png",
            verbose=False,
        )
    manage_figure.animate_frames_to_video(
        frames_dir=frames_dir,
        video_path=FIGURE_DIR / "odd-even-split.mp4",
        frames_per_second=24,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    raise SystemExit(
        main(),
    )

## } SCRIPT
