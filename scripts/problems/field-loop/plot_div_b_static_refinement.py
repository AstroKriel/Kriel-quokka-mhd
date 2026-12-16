## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from pathlib import Path

## third-party
import numpy

from matplotlib import figure as mpl_figure
from matplotlib import patches as mpl_patches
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
from ww_quokka_sims.sim_io.field_diagnostics import pdfs, slices
from ww_quokka_sims.sim_io.snapshots import find_snapshots

## local
from local_helpers import paper_style

##
## === DATA STRUCTURES
##


@dataclass(frozen=True)
class ProblemSetup:
    initial_position: tuple[float, float]
    direction: tuple[float, float]
    period: float
    radius: float


##
## === CONSTANTS
##

## inputs and outputs
ROOT_DIR = Path(__file__).parents[3]
DATASET_DIR = ROOT_DIR / "datasets/problems/field-loop/static-refinement/num_base_cells=96-max_level=1/q26-b25-ppm_ep" / "extracted"
FIGURE_PATH = ROOT_DIR / "figures/problems/field-loop/div-b-static-refinement.png"

## plotting details
AXIS_BOUNDS: tuple[tuple[float, float], tuple[float, float]] = ((-1.5, 1.5), (-1.0, 1.0))
TARGET_TIME_FRACTION = 0.52
## rough y ranges of cells inside the loop and outside it; illustrative only
LOOP_Y_RANGE = (-20.0, -17.0)
TAIL_Y_RANGE = (-60.0, -22.0)

##
## === HELPER FUNCTIONS
##


def compute_symmetric_bounds(
    *,
    field: numpy_typing.NDArray[numpy.floating],
) -> bounds_types.IncreasingBounds:
    """Return symmetric bounds set by a percentile of the field magnitude."""
    bound = float(
        numpy.nanpercentile(
            a=numpy.abs(field),
            q=99.9,
        ),
    )
    return bounds_types.IncreasingBounds(
        lower=-bound,
        upper=bound,
    )


def compute_loop_center_at_time(
    *,
    problem_setup: ProblemSetup,
    sim_time: float,
) -> tuple[float, float]:
    """Return the true advected centre of the loop at `sim_time`, wrapped into the periodic domain."""

    def wrap_into_periodic_domain(
        *,
        value: float,
        bounds: tuple[float, float],
    ) -> float:
        span = bounds[1] - bounds[0]
        return (value - bounds[0]) % span + bounds[0]

    unwrapped_x0 = problem_setup.initial_position[0] + problem_setup.direction[0] * sim_time
    unwrapped_x1 = problem_setup.initial_position[1] + problem_setup.direction[1] * sim_time
    return (
        wrap_into_periodic_domain(
            value=unwrapped_x0,
            bounds=AXIS_BOUNDS[0],
        ),
        wrap_into_periodic_domain(
            value=unwrapped_x1,
            bounds=AXIS_BOUNDS[1],
        ),
    )


def compute_periodic_image_centers(
    *,
    center: tuple[float, float],
) -> list[tuple[float, float]]:
    """Return `center` and its eight copies shifted by one domain length along x_0, x_1, or both."""
    x0_span = AXIS_BOUNDS[0][1] - AXIS_BOUNDS[0][0]
    x1_span = AXIS_BOUNDS[1][1] - AXIS_BOUNDS[1][0]
    image_centers = []
    for x0_shift in (-x0_span, 0.0, x0_span):
        for x1_shift in (-x1_span, 0.0, x1_span):
            image_center = (center[0] + x0_shift, center[1] + x1_shift)
            image_centers.append(image_center)
    return image_centers


def add_advection_arrow(
    *,
    panel: manage_figure.Panel,
    problem_setup: ProblemSetup,
    loop_center: tuple[float, float],
) -> None:
    figure_params = style_figure.get_figure_params()
    artist_params = figure_params.artist_params
    text_size_params = figure_params.text_size_params
    arrow_start = (
        loop_center[0] + problem_setup.radius * problem_setup.direction[0],
        loop_center[1] + problem_setup.radius * problem_setup.direction[1],
    )
    arrow_length = 0.35
    arrow_end = (
        arrow_start[0] + arrow_length * problem_setup.direction[0],
        arrow_start[1] + arrow_length * problem_setup.direction[1],
    )
    panel.annotate(
        text="",
        xy=arrow_end,
        xytext=arrow_start,
        arrowprops={
            "arrowstyle": "-|>",
            "color": "black",
            "linewidth": artist_params.line_width_pt,
            "mutation_scale": text_size_params.annotation_size_pt,
            "shrinkA": 0.0,
            "shrinkB": 0.0,
        },
    )


##
## === PANEL FUNCTIONS
##


def add_range_bar(
    *,
    panel: manage_figure.Panel,
    x_range: tuple[float, float],
    bar_height: float,
    color: str,
    label: str,
    label_is_left: bool,
) -> None:
    figure_params = style_figure.get_figure_params()
    if label_is_left:
        label_anchor = (x_range[0], bar_height)
        label_offset_pt = (-3.0, 0.0)
        label_x_alignment = "right"
        label_y_alignment = "center"
    else:
        label_anchor = (0.5 * (x_range[0] + x_range[1]), bar_height)
        label_offset_pt = (0.0, 2.0)
        label_x_alignment = "center"
        label_y_alignment = "bottom"
    panel.annotate(
        text="",
        xy=(x_range[1], bar_height),
        xytext=(x_range[0], bar_height),
        arrowprops={
            "arrowstyle": "|-|",
            "color": color,
            "linewidth": figure_params.artist_params.line_width_pt,
            "shrinkA": 0.0,
            "shrinkB": 0.0,
            "mutation_scale": 3.0,
        },
    )
    panel.annotate(
        text=label,
        xy=label_anchor,
        xytext=label_offset_pt,
        textcoords="offset points",
        horizontalalignment=label_x_alignment,
        verticalalignment=label_y_alignment,
        color=color,
        fontsize=figure_params.text_size_params.legend_size_pt - 1.0,
    )


def plot_pdf_panel(
    *,
    panel: manage_figure.Panel,
    problem_setup: ProblemSetup,
    divb_pdf_series: tuple[pdfs.FieldPDF, ...],
) -> None:
    num_pdf_times = 10
    figure_params = style_figure.get_figure_params()
    sampled_indices = numpy.linspace(
        start=0,
        stop=len(divb_pdf_series) - 1,
        num=num_pdf_times,
        dtype=int,
    )
    sampled_pdfs = [divb_pdf_series[_sample_index] for _sample_index in sampled_indices]
    time_palette = add_color.make_palette(
        config=add_color.SequentialPaletteConfig(
            palette_name="cmr.bubblegum_r",
            palette_bounds=bounds_types.IncreasingBounds(
                lower=0.05,
                upper=0.85,
            ),
        ),
        value_bounds=bounds_types.IncreasingBounds(
            lower=sampled_pdfs[1].sim_time / problem_setup.period,
            upper=sampled_pdfs[-1].sim_time / problem_setup.period,
        ),
    )
    for pdf_data in sampled_pdfs[1:]:
        bin_centers, log10_pdf = pdf_data.get_pdf(comp_index=0)
        finite_pdf = numpy.isfinite(log10_pdf)
        curve_color = time_palette.mpl_cmap(time_palette.mpl_norm(pdf_data.sim_time / problem_setup.period))
        panel.step(
            bin_centers[finite_pdf],
            log10_pdf[finite_pdf],
            where="mid",
            color=curve_color,
        )
    panel.set_xlabel(r"$y \equiv \log_{10}\!\left(\Delta x\,|\nabla \cdot \vec{b}|\right)$")
    panel.set_ylabel(r"$\log_{10}\!\left(\mathrm{PDF}(y)\right)$")
    panel.set_xlim(-63, -16)
    panel.set_ylim(-3, 0.5)
    add_range_bar(
        panel=panel,
        x_range=TAIL_Y_RANGE,
        bar_height=-0.75,
        color="darkgrey",
        label="surrounding cells",
        label_is_left=False,
    )
    add_range_bar(
        panel=panel,
        x_range=LOOP_Y_RANGE,
        bar_height=0.0,
        color="black",
        label="loop",
        label_is_left=True,
    )
    panel.yaxis.set_label_position("right")
    panel.yaxis.tick_right()
    axis_width = AXIS_BOUNDS[0][1] - AXIS_BOUNDS[0][0]
    axis_height = AXIS_BOUNDS[1][1] - AXIS_BOUNDS[1][0]
    panel.set_box_aspect(axis_height / axis_width)
    panel_gaps = figure_params.figure_layout.panel_gaps
    frame_params = figure_params.frame_params
    add_color.add_colorbar(
        panels=panel,
        palette=time_palette,
        label=r"$t / T$",
        colorbar_side="top",
        colorbar_gap_pt=panel_gaps.row_pt / 2.0,
        label_gap_pt=frame_params.axis_label_gap_pt * 2.0,
    )


def plot_slice_panel(
    *,
    panel: manage_figure.Panel,
    problem_setup: ProblemSetup,
    divb_slice: slices.FieldSlice,
) -> None:
    """Plot the div-b slice nearest the chosen target time, with a colorbar and a time label."""
    figure_params = style_figure.get_figure_params()
    artist_params = figure_params.artist_params
    frame_params = figure_params.frame_params
    panel_gaps = figure_params.figure_layout.panel_gaps
    palette_config = add_color.DivergingPaletteConfig(
        mid_value=0.0,
        palette_name="cmr.prinsenvlag",
        palette_bounds=bounds_types.IncreasingBounds(
            lower=0.15,
            upper=0.85,
        ),
    )
    scaled_field = divb_slice.sarray_2d / 1.0e-16
    colorbar_bounds = compute_symmetric_bounds(field=scaled_field)
    plot_data.plot_2d_array(
        panel=panel,
        array_2d=scaled_field,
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
        colorbar_bounds=colorbar_bounds,
        palette_config=palette_config,
        add_colorbar=False,
    )
    palette = add_color.make_palette(
        config=palette_config,
        value_bounds=colorbar_bounds,
    )
    add_color.add_colorbar(
        panels=panel,
        palette=palette,
        label=r"$10^{16} \ (\nabla \cdot \vec{b})$",
        colorbar_side="top",
        colorbar_gap_pt=panel_gaps.row_pt / 2.0,
        label_gap_pt=frame_params.axis_label_gap_pt * 2.0,
    )
    loop_center = compute_loop_center_at_time(
        problem_setup=problem_setup,
        sim_time=divb_slice.sim_time,
    )
    for loop_image_center in compute_periodic_image_centers(center=loop_center):
        loop_outline = mpl_patches.Circle(
            xy=loop_image_center,
            radius=problem_setup.radius,
            fill=False,
            edgecolor="black",
            linestyle="--",
            linewidth=artist_params.line_width_pt,
        )
        panel.add_patch(loop_outline)
    amr_region_bounds: tuple[tuple[float, float], tuple[float, float]] = ((-1.45, -0.4), (-0.95, 0.95))
    (amr_x0_min, amr_x0_max), (amr_x1_min, amr_x1_max) = amr_region_bounds
    amr_region_outline = mpl_patches.Rectangle(
        xy=(amr_x0_min, amr_x1_min),
        width=amr_x0_max - amr_x0_min,
        height=amr_x1_max - amr_x1_min,
        fill=False,
        edgecolor="blue",
        linestyle="--",
        linewidth=artist_params.line_width_pt,
    )
    panel.add_patch(amr_region_outline)
    add_advection_arrow(
        panel=panel,
        problem_setup=problem_setup,
        loop_center=loop_center,
    )
    annotate_panel.add_text(
        panel=panel,
        x_pos_fraction=0.25,
        y_pos_fraction=0.7,
        label=r"\shortstack{refinement\\region}",
        rotate_deg=90.0,
        x_alignment=box_positions.Positions.Side.Left,
        y_alignment=box_positions.Positions.Center.Center,
        text_color="blue",
    )
    panel.set_xlabel(r"$x_0$")
    panel.set_ylabel(r"$x_1$")
    annotate_panel.add_text(
        panel=panel,
        x_pos_fraction=0.55,
        y_pos_fraction=0.05,
        label=rf"$t / T = {divb_slice.sim_time / problem_setup.period:.2f}$",
        x_alignment=box_positions.Positions.Center.Center,
        y_alignment=box_positions.Positions.Side.Bottom,
    )


def plot_field_loop_divb(
    *,
    problem_setup: ProblemSetup,
    divb_pdf_series: tuple[pdfs.FieldPDF, ...],
    divb_slice: slices.FieldSlice,
) -> mpl_figure.Figure:
    figure, panel_grid = manage_figure.create_figure_grid(
        num_panel_rows=1,
        num_panel_cols=2,
        panel_aspect_ratio=3.0 / 2.0,
        figure_layout=style_figure.FigureLayout(
            figure_width=paper_style.page_width(fraction=0.95),
        ),
    )
    plot_slice_panel(
        panel=panel_grid[0, 0],
        problem_setup=problem_setup,
        divb_slice=divb_slice,
    )
    plot_pdf_panel(
        panel=panel_grid[0, 1],
        problem_setup=problem_setup,
        divb_pdf_series=divb_pdf_series,
    )
    return figure


##
## === PROGRAM MAIN
##


def main() -> None:
    paper_style.setup_plotting_script()
    manage_io.create_directory(
        directory=FIGURE_PATH.parent,
        verbose=False,
    )
    divb_slice_glob = "divb-slice=x_2-index=*.npz"
    divb_pdf_glob = "divb_dimensionless-pdf-index=*.json"
    divb_pdf_paths = sorted(DATASET_DIR.glob(divb_pdf_glob))
    if not divb_pdf_paths:
        raise FileNotFoundError(f"no PDF matching `{divb_pdf_glob}` found in: {DATASET_DIR}.")
    divb_pdf_series = tuple(pdfs.FieldPDF.load_from_file(file_path=_divb_pdf_path) for _divb_pdf_path in divb_pdf_paths)
    advection_angle = numpy.arctan2(3.0, 2.0)
    problem_setup = ProblemSetup(
        initial_position=(0.0, 0.0),
        direction=(numpy.sin(advection_angle), numpy.cos(advection_angle)),
        period=(AXIS_BOUNDS[0][1] - AXIS_BOUNDS[0][0]) / numpy.sin(advection_angle),
        radius=0.5,
    )
    divb_slice_path = find_snapshots.find_npz_near_time(
        extracted_dir=DATASET_DIR,
        glob_pattern=divb_slice_glob,
        target_time=TARGET_TIME_FRACTION * problem_setup.period,
    )
    divb_slice = slices.FieldSlice.load_from_file(file_path=divb_slice_path)
    figure = plot_field_loop_divb(
        problem_setup=problem_setup,
        divb_pdf_series=divb_pdf_series,
        divb_slice=divb_slice,
    )
    manage_figure.save_and_close_figure(
        figure=figure,
        figure_path=FIGURE_PATH,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    raise SystemExit(
        main(),
    )

## } SCRIPT
