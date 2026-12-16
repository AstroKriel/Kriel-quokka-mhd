## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from pathlib import Path

## third-party
import numpy

from matplotlib import ticker as mpl_ticker
from numpy import typing as numpy_typing

## personal
from jormi.ww_io import manage_io
from jormi.ww_plots import (
    add_color,
    annotate_panel,
    manage_figure,
    plot_data,
    style_figure,
)
from jormi.ww_types import bounds_types, box_positions

## local
from local_helpers import paper_style, plot_slices

##
## === DATA STRUCTURES
##


@dataclass(frozen=True)
class DataSlice:
    sim_time: float
    current_density: numpy_typing.NDArray[numpy.floating]


##
## === CONSTANTS
##

## inputs and outputs
ROOT_DIR: Path = Path(__file__).parents[3]
EXTRACTED_DIR: Path = ROOT_DIR / "datasets/problems/current-sheet/num_cells=1024/q26-b25-ppm_ep/quokka-astro/commit=9ae88e97c/extracted"
FIGURE_DIR: Path = ROOT_DIR / "figures/problems/current-sheet/num_cells=1024"
MOVIE_PATH: Path = FIGURE_DIR / "current-density.mp4"
FRAMES_DIR: Path = FIGURE_DIR / "current-density-frames.gitignored"

## plotting details
ARRAY_AXES: plot_data.ArrayAxes = plot_data.ArrayAxes(
    data_format="xy",
    axis0_bounds=bounds_types.StrictlyIncreasingBounds(
        lower=-0.5,
        upper=0.5,
    ),
    axis1_bounds=bounds_types.StrictlyIncreasingBounds(
        lower=-0.5,
        upper=0.5,
    ),
)
MAJOR_TICK_STEP: float = 0.25
MINOR_TICK_STEP: float = 0.05
LABELED_TICK_VALUES: tuple[float, ...] = (-0.25, 0.25)
PALETTE_NAME: str = "pink-white-green"
COLORBAR_LABEL: str = r"$\mathrm{sgn}(j_2)\,\log_{10}\!\left(1 + |j_2|\right)$"
FRAMES_PER_SECOND: int = 24

##
## === HELPER FUNCTIONS
##


def load_data_series(
    *,
    extracted_dir: Path,
) -> list[DataSlice]:
    """Load every current density slice in `extracted_dir`, ordered by simulation time."""
    slice_paths = sorted(extracted_dir.glob("current_density-comp=x_2-slice=x_2-index=*.npz"))
    if not slice_paths:
        raise FileNotFoundError(f"no current density slices found in: {extracted_dir}.")
    data_series = []
    for _slice_path in slice_paths:
        with numpy.load(_slice_path) as dataset:
            data_series.append(
                DataSlice(
                    sim_time=float(dataset["sim_time"]),
                    current_density=dataset["sarray_2d"],
                ),
            )
    return sorted(data_series, key=lambda _data_slice: _data_slice.sim_time)


## copied from `plot_evolution.py`
def compute_upper_bound_value(
    *,
    slice_values: numpy_typing.NDArray[numpy.floating],
) -> float:
    absolute_slice_values = numpy.abs(slice_values)
    upper_bound_value = float(
        numpy.nanpercentile(
            absolute_slice_values,
            99.9,
        ),
    )
    if upper_bound_value == 0.0:
        upper_bound_value = float(numpy.nanmax(absolute_slice_values))
    return upper_bound_value


## copied from `plot_evolution.py`
def compute_signed_log10(
    current_density: numpy_typing.NDArray[numpy.floating],
) -> numpy_typing.NDArray[numpy.floating]:
    return numpy.sign(current_density) * numpy.log10(1.0 + numpy.abs(current_density))


##
## === PANEL FUNCTIONS
##


def plot_frame(
    *,
    panel: manage_figure.Panel,
    data_slice: DataSlice,
    log10_bounds: bounds_types.IncreasingBounds,
    palette_config: add_color.DivergingPaletteConfig,
) -> None:
    figure_params = style_figure.get_figure_params()
    frame_params = figure_params.frame_params
    text_size_params = figure_params.text_size_params
    theme_params = figure_params.theme_params
    data_range = (
        float(numpy.nanmin(data_slice.current_density)),
        float(numpy.nanmax(data_slice.current_density)),
    )
    plot_data.plot_2d_array(
        panel=panel,
        array_2d=compute_signed_log10(data_slice.current_density),
        array_axes=ARRAY_AXES,
        colorbar_bounds=log10_bounds,
        palette_config=palette_config,
        add_colorbar=False,
    )
    annotate_panel.add_text(
        panel=panel,
        x_pos_fraction=0.5,
        y_pos_fraction=0.95,
        label=rf"$t = {data_slice.sim_time:.2f}$",
        x_alignment=box_positions.Positions.Center.Center,
        y_alignment=box_positions.Positions.Side.Top,
    )
    panel.text(
        0.5,
        0.05,
        rf"$j_2 \in [{data_range[0]:.1f},\ {data_range[1]:.1f}]$",
        transform=panel.transAxes,
        horizontalalignment="center",
        verticalalignment="bottom",
        fontsize=text_size_params.annotation_size_pt - 2.0,
        color=theme_params.foreground_color,
    )
    for _axis in (panel.xaxis, panel.yaxis):
        _axis.set_major_locator(mpl_ticker.MultipleLocator(MAJOR_TICK_STEP))
        _axis.set_minor_locator(mpl_ticker.MultipleLocator(MINOR_TICK_STEP))
        _axis.set_major_formatter(
            plot_slices.make_domain_tick_formatter(labeled_tick_values=LABELED_TICK_VALUES),
        )
    panel.set_xlabel(r"$x_0$")
    panel.set_ylabel(r"$x_1$")
    add_color.add_colorbar(
        panels=panel,
        palette=add_color.make_palette(
            config=palette_config,
            value_bounds=log10_bounds,
        ),
        label=COLORBAR_LABEL,
        colorbar_side="top",
        label_gap_pt=frame_params.axis_label_gap_pt * 2.0,
    )


##
## === PROGRAM MAIN
##


def main() -> None:
    paper_style.setup_plotting_script()
    manage_io.create_directory(
        directory=FRAMES_DIR,
        verbose=False,
    )
    data_series = load_data_series(extracted_dir=EXTRACTED_DIR)
    shared_upper_bound_value = max(
        compute_upper_bound_value(slice_values=_data_slice.current_density) for _data_slice in data_series
    )
    shared_log10_upper_bound_value = float(numpy.log10(1.0 + shared_upper_bound_value))
    log10_bounds = bounds_types.IncreasingBounds(
        lower=-shared_log10_upper_bound_value,
        upper=shared_log10_upper_bound_value,
    )
    palette_config = add_color.DivergingPaletteConfig(
        mid_value=0.0,
        palette_name=PALETTE_NAME,
    )
    for _frame_index, _data_slice in enumerate(data_series):
        figure, panel = manage_figure.create_figure(
            panel_aspect_ratio=1.0,
            figure_layout=style_figure.FigureLayout(
                figure_width=paper_style.column_width(fraction=1.0),
            ),
        )
        plot_frame(
            panel=panel,
            data_slice=_data_slice,
            log10_bounds=log10_bounds,
            palette_config=palette_config,
        )
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=FRAMES_DIR / f"frame_{_frame_index:04d}.png",
            verbose=False,
        )
    manage_figure.animate_frames_to_video(
        frames_dir=FRAMES_DIR,
        video_path=MOVIE_PATH,
        frames_per_second=FRAMES_PER_SECOND,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    raise SystemExit(
        main(),
    )

## } SCRIPT
