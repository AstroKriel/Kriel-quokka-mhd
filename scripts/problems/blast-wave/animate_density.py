## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from pathlib import Path

## third-party
import numpy

from matplotlib import colorbar as mpl_colorbar
from matplotlib import ticker as mpl_ticker
from numpy import typing as numpy_typing
from scipy import ndimage as scipy_ndimage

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
class DensitySlice:
    sim_time: float
    log10_density: numpy_typing.NDArray[numpy.floating]


##
## === CONSTANTS
##

## inputs and outputs
ROOT_DIR: Path = Path(__file__).parents[3]
EXTRACTED_DIR: Path = ROOT_DIR / "datasets/problems/blast-wave/num_cells=128/q26-b25-ppm_ep/quokka-astro/commit=9ae88e97c/extracted"
FIGURE_DIR: Path = ROOT_DIR / "figures/problems/blast-wave/num_cells=128"
MOVIE_PATH: Path = FIGURE_DIR / "density.mp4"
FRAMES_DIR: Path = FIGURE_DIR / "density-frames.gitignored"
NUM_CELLS: int = 128

## plotting details
AXIS_BOUNDS: tuple[tuple[float, float], tuple[float, float]] = ((-0.5, 0.5), (-0.5, 0.5))
MAJOR_TICK_STEP: float = 0.25
MINOR_TICK_STEP: float = 0.05
LABELED_TICK_VALUES: tuple[float, ...] = (-0.25, 0.25)
CONTOUR_LEVELS: tuple[float, ...] = (-0.0075, 0.0075)
CONTOUR_COLORS: tuple[str, ...] = ("blue", "red")
PALETTE_NAME: str = "blue-white-red"
COLORBAR_BOUNDS: bounds_types.IncreasingBounds = bounds_types.IncreasingBounds(
    lower=-0.8,
    upper=0.55,
)
FRAMES_PER_SECOND: int = 24

##
## === HELPER FUNCTIONS
##


def load_density_series(
    *,
    extracted_dir: Path,
) -> list[DensitySlice]:
    """Load every density slice in `extracted_dir`, ordered by simulation time."""
    slice_paths = sorted(extracted_dir.glob("density-slice=x_2-index=*.npz"))
    if not slice_paths:
        raise FileNotFoundError(f"no density slices found in: {extracted_dir}.")
    density_series = []
    for _slice_path in slice_paths:
        with numpy.load(_slice_path) as data:
            density_series.append(
                DensitySlice(
                    sim_time=float(data["sim_time"]),
                    log10_density=numpy.log10(data["sarray_2d"]),
                ),
            )
    return sorted(density_series, key=lambda _density_slice: _density_slice.sim_time)


## copied from `plot_resolution_comparison.py`
def compute_smoothed_slice(
    *,
    array_2d: numpy_typing.NDArray[numpy.floating],
) -> numpy_typing.NDArray[numpy.floating]:
    """
    Smooth by a fixed physical length (not a fixed cell count), so background noise is suppressed
    the same way at every resolution, rather than the coarser grid looking artificially cleaner.
    """
    domain_width = AXIS_BOUNDS[0][1] - AXIS_BOUNDS[0][0]
    cell_size = domain_width / array_2d.shape[0]
    smoothing_length = 0.1 * domain_width / NUM_CELLS
    smoothing_sigma = smoothing_length / cell_size
    return scipy_ndimage.gaussian_filter(array_2d, sigma=smoothing_sigma)


## copied from `plot_resolution_comparison.py`
def overlay_contours(
    *,
    panel: manage_figure.Panel,
    slice_2d: numpy_typing.NDArray[numpy.floating],
) -> None:
    num_rows, num_cols = slice_2d.shape
    grid_x, grid_y = numpy.meshgrid(
        numpy.linspace(AXIS_BOUNDS[0][0], AXIS_BOUNDS[0][1], num_cols),
        numpy.linspace(AXIS_BOUNDS[1][0], AXIS_BOUNDS[1][1], num_rows),
    )
    panel.contour(
        grid_x,
        grid_y,
        slice_2d.T,
        levels=list(CONTOUR_LEVELS),
        colors=list(CONTOUR_COLORS),
        linestyles="solid",
        linewidths=0.5,
        alpha=0.35,
        zorder=1,
    )


## copied from `plot_resolution_comparison.py`
def mark_contour_levels_on_cbar(
    *,
    cbar: mpl_colorbar.Colorbar,
) -> None:
    for level, color in zip(CONTOUR_LEVELS, CONTOUR_COLORS, strict=True):
        cbar.ax.axvline(
            x=level,
            color=color,
            linewidth=0.5,
            zorder=10,
        )


## copied from `plot_resolution_comparison.py`
def compute_zero_centred_palette_bounds(
    *,
    value_bounds: bounds_types.IncreasingBounds,
) -> bounds_types.IncreasingBounds:
    """
    Return `palette_bounds` that put `value=0` at the centre of the colormap (0.5) via a single
    linear map (no piecewise/stretched norm): the palette end on the smaller-magnitude side of
    zero is pulled in from its natural extreme (0.0 or 1.0); the larger-magnitude side keeps its
    full extreme.
    """
    value_lo = value_bounds.lower
    value_hi = value_bounds.upper
    if not (value_lo < 0.0 < value_hi):
        raise ValueError(f"`value_bounds` must straddle zero, got {value_bounds}.")
    zero_fraction = -value_lo / (value_hi - value_lo)
    if zero_fraction >= 0.5:
        return bounds_types.IncreasingBounds(
            lower=0.0,
            upper=0.5 / zero_fraction,
        )
    return bounds_types.IncreasingBounds(
        lower=(0.5 - zero_fraction) / (1.0 - zero_fraction),
        upper=1.0,
    )


## copied from `plot_resolution_comparison.py`
def configure_domain_ticks(
    *,
    panel: manage_figure.Panel,
) -> None:
    figure_params = style_figure.get_figure_params()
    theme_params = figure_params.theme_params
    for axis in (panel.xaxis, panel.yaxis):
        axis.set_major_locator(mpl_ticker.MultipleLocator(MAJOR_TICK_STEP))
        axis.set_minor_locator(mpl_ticker.MultipleLocator(MINOR_TICK_STEP))
        axis.set_major_formatter(
            plot_slices.make_domain_tick_formatter(labeled_tick_values=LABELED_TICK_VALUES),
        )
    panel.tick_params(
        which="both",
        color=theme_params.foreground_color,
        labelbottom=True,
        labeltop=False,
        labelleft=True,
        labelright=False,
    )


##
## === PANEL FUNCTIONS
##


def plot_frame(
    *,
    panel: manage_figure.Panel,
    density_slice: DensitySlice,
    palette_config: add_color.SequentialPaletteConfig,
) -> None:
    figure_params = style_figure.get_figure_params()
    frame_params = figure_params.frame_params
    panel_gaps = figure_params.figure_layout.panel_gaps
    text_size_params = figure_params.text_size_params
    plot_data.plot_2d_array(
        panel=panel,
        array_2d=density_slice.log10_density,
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
    overlay_contours(
        panel=panel,
        slice_2d=compute_smoothed_slice(array_2d=density_slice.log10_density),
    )
    annotate_panel.add_text(
        panel=panel,
        x_pos_fraction=0.05,
        y_pos_fraction=0.95,
        label=rf"${NUM_CELLS}^3$",
        x_alignment=box_positions.Positions.Side.Left,
        y_alignment=box_positions.Positions.Side.Top,
        text_size_pt=text_size_params.axis_label_size_pt,
    )
    annotate_panel.add_text(
        panel=panel,
        x_pos_fraction=0.95,
        y_pos_fraction=0.05,
        label=rf"$t = {density_slice.sim_time:.3f}$",
        x_alignment=box_positions.Positions.Side.Right,
        y_alignment=box_positions.Positions.Side.Bottom,
        text_size_pt=text_size_params.axis_label_size_pt,
    )
    configure_domain_ticks(panel=panel)
    panel.set_xlabel(r"$x_0$")
    panel.set_ylabel(r"$x_1$")
    cbar = add_color.add_colorbar(
        panels=panel,
        palette=add_color.make_palette(
            config=palette_config,
            value_bounds=COLORBAR_BOUNDS,
        ),
        label=r"$\log_{10}(\rho / \rho_\mathrm{bg})$",
        colorbar_side="top",
        colorbar_gap_pt=panel_gaps.row_pt / 2.0,
        label_gap_pt=frame_params.axis_label_gap_pt * 2.0,
    )
    mark_contour_levels_on_cbar(cbar=cbar)


##
## === PROGRAM MAIN
##


def main() -> None:
    paper_style.setup_plotting_script()
    manage_io.create_directory(
        directory=FRAMES_DIR,
        verbose=False,
    )
    palette_config = add_color.SequentialPaletteConfig(
        palette_name=PALETTE_NAME,
        palette_bounds=compute_zero_centred_palette_bounds(value_bounds=COLORBAR_BOUNDS),
    )
    density_series = load_density_series(extracted_dir=EXTRACTED_DIR)
    for _frame_index, _density_slice in enumerate(density_series):
        figure, panel = manage_figure.create_figure(
            panel_aspect_ratio=1.0,
            figure_layout=style_figure.FigureLayout(
                figure_width=paper_style.column_width(fraction=1.0),
            ),
        )
        plot_frame(
            panel=panel,
            density_slice=_density_slice,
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
