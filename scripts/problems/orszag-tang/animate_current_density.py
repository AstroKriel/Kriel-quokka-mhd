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
from jormi.ww_arrays import guard_nonfinite_values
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
class CurrentDensitySlice:
    sim_time: float
    log10_scaled_current_density: numpy_typing.NDArray[numpy.floating]


##
## === CONSTANTS
##

## inputs and outputs
ROOT_DIR: Path = Path(__file__).parents[3]
EXTRACTED_DIR: Path = ROOT_DIR / "datasets/problems/orszag-tang/num_cells=1024/q26-b25-ppm_ep/quokka-astro/commit=9ae88e97c/extracted"
FIGURE_DIR: Path = ROOT_DIR / "figures/problems/orszag-tang/num_cells=1024"
MOVIE_PATH: Path = FIGURE_DIR / "current-density.mp4"
FRAMES_DIR: Path = FIGURE_DIR / "current-density-frames.gitignored"
NUM_CELLS: int = 1024

## plotting details
AXIS_BOUNDS: tuple[tuple[float, float], tuple[float, float]] = ((-0.5, 0.5), (-0.5, 0.5))
MAJOR_TICK_STEP: float = 0.25
MINOR_TICK_STEP: float = 0.05
LABELED_TICK_VALUES: tuple[float, ...] = (-0.25, 0.25)
PALETTE_NAME: str = "cmr.wildfire_r"
PALETTE_BOUNDS: bounds_types.IncreasingBounds = bounds_types.IncreasingBounds(
    lower=0.2,
    upper=1.0,
)
COLORBAR_BOUNDS: bounds_types.IncreasingBounds = bounds_types.IncreasingBounds(
    lower=-2.1,
    upper=-0.35,
)
COLORBAR_LABEL: str = r"$\log_{10} \left( \Delta x \, |\nabla \times \vec{b}| \right)$"
COLORBAR_GAP_PT: float = 2.5
FRAMES_PER_SECOND: int = 24

##
## === HELPER FUNCTIONS
##


def load_current_density_series(
    *,
    extracted_dir: Path,
) -> list[CurrentDensitySlice]:
    """Load every current density slice in `extracted_dir` as log10(cell size times magnitude), ordered by simulation time."""
    slice_paths = sorted(extracted_dir.glob("current_density_magnitude-slice=x_2-index=*.npz"))
    if not slice_paths:
        raise FileNotFoundError(f"no current density slices found in: {extracted_dir}.")
    current_density_series = []
    for _slice_path in slice_paths:
        with numpy.load(_slice_path) as data:
            sarray_2d = data["sarray_2d"]
            cell_size = (AXIS_BOUNDS[0][1] - AXIS_BOUNDS[0][0]) / sarray_2d.shape[0]
            current_density_series.append(
                CurrentDensitySlice(
                    sim_time=float(data["sim_time"]),
                    log10_scaled_current_density=guard_nonfinite_values.compute_safe_log10(cell_size * numpy.abs(sarray_2d)),
                ),
            )
    return sorted(current_density_series, key=lambda _current_density_slice: _current_density_slice.sim_time)


## copied from `plot_structure_zoomins.py` (`configure_main_ticks`), with labels on the bottom and left
def configure_domain_ticks(
    *,
    panel: manage_figure.Panel,
) -> None:
    for axis in (panel.xaxis, panel.yaxis):
        axis.set_major_locator(mpl_ticker.MultipleLocator(MAJOR_TICK_STEP))
        axis.set_minor_locator(mpl_ticker.MultipleLocator(MINOR_TICK_STEP))
        axis.set_major_formatter(
            plot_slices.make_domain_tick_formatter(labeled_tick_values=LABELED_TICK_VALUES),
        )
    panel.tick_params(
        which="both",
        color="white",
        labelbottom=True,
        labeltop=False,
        labelleft=True,
        labelright=False,
    )


##
## === PANEL FUNCTIONS
##


## copied from `plot_structure_zoomins.py` (`plot_sarray_2d`), always with the colorbar
def plot_current_density(
    *,
    panel: manage_figure.Panel,
    log10_scaled_current_density: numpy_typing.NDArray[numpy.floating],
) -> None:
    palette_config = add_color.SequentialPaletteConfig(
        palette_name=PALETTE_NAME,
        palette_bounds=PALETTE_BOUNDS,
    )
    clipped_sarray_2d = numpy.clip(log10_scaled_current_density, COLORBAR_BOUNDS.lower, COLORBAR_BOUNDS.upper)
    plot_data.plot_2d_array(
        panel=panel,
        array_2d=clipped_sarray_2d,
        array_axes=plot_data.ArrayAxes(
            data_format="xy",
            axis0_bounds=bounds_types.StrictlyIncreasingBounds(
                lower=AXIS_BOUNDS[0][0],
                upper=AXIS_BOUNDS[0][1],
            ),
            axis1_bounds=bounds_types.StrictlyIncreasingBounds(
                lower=AXIS_BOUNDS[1][0],
                upper=AXIS_BOUNDS[1][1],
            ),
        ),
        colorbar_bounds=COLORBAR_BOUNDS,
        palette_config=palette_config,
        add_colorbar=False,
    )
    frame_params = style_figure.get_figure_params().frame_params
    add_color.add_colorbar(
        panels=panel,
        palette=add_color.make_palette(
            config=palette_config,
            value_bounds=COLORBAR_BOUNDS,
        ),
        label=COLORBAR_LABEL,
        colorbar_side="top",
        colorbar_gap_pt=COLORBAR_GAP_PT,
        label_gap_pt=frame_params.axis_label_gap_pt * 2.0,
    )


def plot_frame(
    *,
    panel: manage_figure.Panel,
    current_density_slice: CurrentDensitySlice,
) -> None:
    text_size_pt = style_figure.get_figure_params().text_size_params.axis_label_size_pt
    plot_current_density(
        panel=panel,
        log10_scaled_current_density=current_density_slice.log10_scaled_current_density,
    )
    annotate_panel.add_text(
        panel=panel,
        x_pos_fraction=0.05,
        y_pos_fraction=0.95,
        label=rf"${NUM_CELLS}^2$",
        x_alignment=box_positions.Positions.Side.Left,
        y_alignment=box_positions.Positions.Side.Top,
        text_color="white",
        text_size_pt=text_size_pt,
    )
    annotate_panel.add_text(
        panel=panel,
        x_pos_fraction=0.95,
        y_pos_fraction=0.05,
        label=rf"$t = {current_density_slice.sim_time:.2f}$",
        x_alignment=box_positions.Positions.Side.Right,
        y_alignment=box_positions.Positions.Side.Bottom,
        text_color="white",
        text_size_pt=text_size_pt,
    )
    configure_domain_ticks(panel=panel)
    panel.set_xlabel(r"$x_0$")
    panel.set_ylabel(r"$x_1$")


##
## === PROGRAM MAIN
##


def main() -> None:
    paper_style.setup_plotting_script()
    manage_io.create_directory(
        directory=FRAMES_DIR,
        verbose=False,
    )
    current_density_series = load_current_density_series(extracted_dir=EXTRACTED_DIR)
    for _frame_index, _current_density_slice in enumerate(current_density_series):
        figure, panel = manage_figure.create_figure(
            panel_aspect_ratio=1.0,
            figure_layout=style_figure.FigureLayout(
                figure_width=paper_style.column_width(fraction=1.0),
            ),
        )
        plot_frame(
            panel=panel,
            current_density_slice=_current_density_slice,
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
