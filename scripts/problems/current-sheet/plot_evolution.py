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
from ww_quokka_sims.sim_io.snapshots import find_snapshots

## local
from local_helpers import paper_style, plot_slices

##
## === DATA STRUCTURES
##


@dataclass(frozen=True)
class DataSlice:
    sim_time: float
    current_density: numpy_typing.NDArray[numpy.floating]


@dataclass(frozen=True)
class DataPanel:
    data_slice: DataSlice
    data_range: tuple[float, float]


##
## === CONSTANTS
##

## inputs and outputs
ROOT_DIR = Path(__file__).parents[3]
DATASET_DIR = ROOT_DIR / "datasets/problems/current-sheet/num_cells=1024/q26-b25-ppm"
FIGURE_PATH = ROOT_DIR / "figures/problems/current-sheet/current-density-evolution.png"
TARGET_TIMES = (0.0, 0.5, 3.0, 10.0)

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
LABELED_TICK_VALUES = (-0.25, 0.25)

##
## === HELPER FUNCTIONS
##


def load_data_slices() -> list[DataSlice]:
    data_slices = []
    for target_time in TARGET_TIMES:
        data_path = find_snapshots.find_npz_near_time(
            extracted_dir=DATASET_DIR / "extracted",
            glob_pattern="current_density-comp=x_2-slice=x_2-index=*.npz",
            target_time=target_time,
        )
        with numpy.load(data_path) as dataset:
            data_slices.append(
                DataSlice(
                    sim_time=float(dataset["sim_time"]),
                    current_density=dataset["sarray_2d"],
                ),
            )
    return data_slices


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


def compute_signed_log10(
    current_density: numpy_typing.NDArray[numpy.floating],
) -> numpy_typing.NDArray[numpy.floating]:
    return numpy.sign(current_density) * numpy.log10(1.0 + numpy.abs(current_density))


##
## === PROGRAM MAIN
##


def main() -> None:
    paper_style.setup_plotting_script()
    figure_params = style_figure.get_figure_params()
    frame_params = figure_params.frame_params
    text_size_params = figure_params.text_size_params
    theme_params = figure_params.theme_params
    major_tick_step = 0.25
    minor_tick_step = 0.05
    panel_gaps = style_figure.PanelGaps(
        row_pt=5.0,
        col_pt=5.0,
    )
    manage_io.create_directory(
        directory=FIGURE_PATH.parent,
        verbose=False,
    )
    data_slices = load_data_slices()
    data_panels = [
        DataPanel(
            data_slice=data_slice,
            data_range=(
                float(numpy.nanmin(data_slice.current_density)),
                float(numpy.nanmax(data_slice.current_density)),
            ),
        ) for data_slice in data_slices
    ]
    palette_config = add_color.DivergingPaletteConfig(
        mid_value=0.0,
        palette_name="pink-white-green",
    )
    num_rows = 2
    num_cols = 2
    figure, panel_grid = manage_figure.create_figure_grid(
        num_panel_rows=num_rows,
        num_panel_cols=num_cols,
        panel_aspect_ratio=1.0,
        figure_layout=style_figure.FigureLayout(
            figure_width=paper_style.column_width(fraction=1.0),
            panel_gaps=panel_gaps,
        ),
    )
    shared_upper_bound_value = max(
        compute_upper_bound_value(slice_values=data_slice.current_density) for data_slice in data_slices
    )
    shared_log10_upper_bound_value = float(numpy.log10(1.0 + shared_upper_bound_value))
    shared_log10_bounds = bounds_types.IncreasingBounds(
        lower=-shared_log10_upper_bound_value,
        upper=shared_log10_upper_bound_value,
    )
    for panel_index, data_panel in enumerate(data_panels):
        row_index, col_index = divmod(panel_index, num_cols)
        panel = panel_grid[row_index, col_index]
        plot_data.plot_2d_array(
            panel=panel,
            array_2d=compute_signed_log10(data_panel.data_slice.current_density),
            array_axes=ARRAY_AXES,
            colorbar_bounds=shared_log10_bounds,
            palette_config=palette_config,
            add_colorbar=False,
        )
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.5,
            y_pos_fraction=0.95,
            label=rf"$t = {data_panel.data_slice.sim_time:.1f}$",
            x_alignment=box_positions.Positions.Center.Center,
            y_alignment=box_positions.Positions.Side.Top,
        )
        panel.text(
            0.9,
            0.5,
            rf"$j_2 \in [{data_panel.data_range[0]:.1f},\ {data_panel.data_range[1]:.1f}]$",
            transform=panel.transAxes,
            rotation=90.0,
            rotation_mode="anchor",
            horizontalalignment="center",
            verticalalignment="center",
            fontsize=text_size_params.annotation_size_pt - 2.0,
            color=theme_params.foreground_color,
        )
        for axis in (panel.xaxis, panel.yaxis):
            axis.set_major_locator(mpl_ticker.MultipleLocator(major_tick_step))
            axis.set_minor_locator(mpl_ticker.MultipleLocator(minor_tick_step))
            axis.set_major_formatter(
                plot_slices.make_domain_tick_formatter(labeled_tick_values=LABELED_TICK_VALUES),
            )
        panel.tick_params(
            labelbottom=(row_index == num_rows - 1),
            labelleft=(col_index == 0),
        )
    palette = add_color.make_palette(
        config=palette_config,
        value_bounds=shared_log10_bounds,
    )
    add_color.add_colorbar(
        panels=panel_grid,
        palette=palette,
        label=r"$\mathrm{sgn}(j_2)\,\log_{10}\!\left(1 + |j_2|\right)$",
        colorbar_side="top",
        label_gap_pt=frame_params.axis_label_gap_pt * 2.0,
    )
    annotate_panel.add_shared_axis_label(
        panels=panel_grid,
        label=r"$x_0$",
        side=box_positions.Positions.Side.Bottom,
    )
    annotate_panel.add_shared_axis_label(
        panels=panel_grid,
        label=r"$x_1$",
        side=box_positions.Positions.Side.Left,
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
