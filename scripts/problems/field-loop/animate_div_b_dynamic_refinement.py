## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from pathlib import Path

## third-party
import numpy

from matplotlib import collections as mpl_collections
from matplotlib import lines as mpl_lines
from matplotlib import patches as mpl_patches
from matplotlib import ticker as mpl_ticker
from numpy import typing as numpy_typing

## personal
from jormi.ww_io import manage_io
from jormi.ww_plots import (
    add_color,
    annotate_panel,
    color_palettes,
    manage_figure,
    plot_data,
    style_figure,
)
from jormi.ww_types import bounds_types, box_positions
from ww_quokka_sims.sim_io.field_diagnostics import slices
from ww_quokka_sims.sim_io.snapshots import amr_box_layout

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


@dataclass(frozen=True)
class RefinedBox:
    """In-plane cell index bounds (end exclusive) on the finest-level grid."""
    amr_level: int
    x0_index_bounds: tuple[int, int]
    x1_index_bounds: tuple[int, int]


@dataclass(frozen=True)
class SlicedBoxLayout:
    """Refined boxes crossing the slice plane; `fine_grid_resolution` is the in-plane cell count on the `finest_level` grid."""
    finest_level: int
    fine_grid_resolution: tuple[int, int]
    refined_boxes: list[RefinedBox]


@dataclass(frozen=True)
class MergedBoxEdge:
    """Straight piece of the box outlines of one level along `along_axis`, sitting at grid line `fixed_index` of the other axis."""
    along_axis: int
    fixed_index: int
    index_bounds: tuple[int, int]


##
## === CONSTANTS
##

## inputs and outputs
ROOT_DIR: Path = Path(__file__).parents[3]
EXTRACTED_DIR: Path = ROOT_DIR / "datasets/problems/field-loop/dynamic-refinement/num_base_cells=48-max_level=3/q26-b25-ppm_ep/quokka-astro/commit=9ae88e97c/extracted"
FIGURE_DIR: Path = ROOT_DIR / "figures/problems/field-loop"
MOVIE_PATH: Path = FIGURE_DIR / "div-b-dynamic-refinement.mp4"
FRAMES_DIR: Path = FIGURE_DIR / "div-b-dynamic-refinement-frames.gitignored"

## plotting details
AXIS_BOUNDS: tuple[tuple[float, float], tuple[float, float]] = ((-1.5, 1.5), (-1.0, 1.0))
BOX_EDGE_LINESTYLE: str = "--"
BOX_EDGE_LINEWIDTH_PT: float = 0.5
FRAMES_PER_SECOND: int = 24

##
## === LOAD DATA
##


## copied from `plot_div_b_dynamic_refinement.py`
def slice_box_layout(
    *,
    box_layout: amr_box_layout.AMRBoxLayout,
) -> SlicedBoxLayout:
    """Return every refined box that crosses the x_2 = 0 slice plane, indexed on the finest-level grid."""
    finest_level = box_layout.max_amr_level
    refined_boxes = []
    for box in box_layout.get_boxes_crossing_plane(
            axis_index=2,
            coordinate=0.0,
    ):
        if box.amr_level == 0:
            continue
        scale_to_finest = box_layout.refinement_ratio**(finest_level - box.amr_level)
        refined_box = RefinedBox(
            amr_level=box.amr_level,
            x0_index_bounds=(box.start_index[0] * scale_to_finest, box.end_index[0] * scale_to_finest),
            x1_index_bounds=(box.start_index[1] * scale_to_finest, box.end_index[1] * scale_to_finest),
        )
        refined_boxes.append(refined_box)
    finest_level_resolution = box_layout.get_level_resolution(amr_level=finest_level)
    return SlicedBoxLayout(
        finest_level=finest_level,
        fine_grid_resolution=(finest_level_resolution[0], finest_level_resolution[1]),
        refined_boxes=refined_boxes,
    )


def load_box_layout(
    *,
    field_slice: slices.FieldSlice,
) -> SlicedBoxLayout:
    box_layout_path = EXTRACTED_DIR / f"amr_boxes-index={field_slice.step_index.get_padded_string(index_width=7)}.json"
    return slice_box_layout(box_layout=amr_box_layout.AMRBoxLayout.load_from_file(file_path=box_layout_path))


##
## === HELPER FUNCTIONS
##


## copied from `plot_div_b_dynamic_refinement.py`
def compute_symmetric_bounds(
    *,
    fields: list[numpy_typing.NDArray[numpy.float64]],
) -> bounds_types.IncreasingBounds:
    """Return symmetric bounds set by a percentile of the magnitude pooled over every field."""
    pooled_values = numpy.concatenate([numpy.ravel(_field) for _field in fields])
    bound = float(
        numpy.nanpercentile(
            a=numpy.abs(pooled_values),
            q=99.9,
        ),
    )
    return bounds_types.IncreasingBounds(
        lower=-bound,
        upper=bound,
    )


## copied from `plot_div_b_dynamic_refinement.py`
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

    raw_x0 = problem_setup.initial_position[0] + problem_setup.direction[0] * sim_time
    raw_x1 = problem_setup.initial_position[1] + problem_setup.direction[1] * sim_time
    return (
        wrap_into_periodic_domain(
            value=raw_x0,
            bounds=AXIS_BOUNDS[0],
        ),
        wrap_into_periodic_domain(
            value=raw_x1,
            bounds=AXIS_BOUNDS[1],
        ),
    )


## copied from `plot_div_b_dynamic_refinement.py`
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


## copied from `plot_div_b_dynamic_refinement.py`
def merge_index_intervals(
    intervals: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return the sorted union of the intervals; touching intervals join into one."""
    merged_intervals: list[tuple[int, int]] = []
    for interval_start, interval_end in sorted(intervals):
        interval_is_mergeable = (len(merged_intervals) > 0) and (interval_start <= merged_intervals[-1][1])
        if interval_is_mergeable:
            previous_start, previous_end = merged_intervals[-1]
            merged_intervals[-1] = (previous_start, max(previous_end, interval_end))
        else:
            merged_intervals.append((interval_start, interval_end))
    return merged_intervals


## copied from `plot_div_b_dynamic_refinement.py`
def subtract_index_intervals(
    *,
    intervals: list[tuple[int, int]],
    removed_intervals: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return the parts of `intervals` outside `removed_intervals`, which must be sorted and disjoint."""
    remaining_intervals: list[tuple[int, int]] = []
    for interval_start, interval_end in intervals:
        cursor = interval_start
        for removed_start, removed_end in removed_intervals:
            removed_interval_is_clear = (removed_end <= cursor) or (removed_start >= interval_end)
            if removed_interval_is_clear:
                continue
            if removed_start > cursor:
                remaining_intervals.append((cursor, removed_start))
            cursor = max(cursor, removed_end)
        if cursor < interval_end:
            remaining_intervals.append((cursor, interval_end))
    return remaining_intervals


## copied from `plot_div_b_dynamic_refinement.py`
def collect_box_edge_intervals(
    *,
    box_layout: SlicedBoxLayout,
    amr_level: int,
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Group the edges of every box on `amr_level` by (along_axis, fixed_index), dropping edges on the domain boundary."""
    edge_intervals: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for refined_box in box_layout.refined_boxes:
        if refined_box.amr_level != amr_level:
            continue
        box_edges = [
            ((0, refined_box.x1_index_bounds[0]), refined_box.x0_index_bounds),
            ((0, refined_box.x1_index_bounds[1]), refined_box.x0_index_bounds),
            ((1, refined_box.x0_index_bounds[0]), refined_box.x1_index_bounds),
            ((1, refined_box.x0_index_bounds[1]), refined_box.x1_index_bounds),
        ]
        for edge_key, index_bounds in box_edges:
            along_axis, fixed_index = edge_key
            normal_resolution = box_layout.fine_grid_resolution[1 - along_axis]
            edge_is_on_boundary = (fixed_index == 0) or (fixed_index == normal_resolution)
            if edge_is_on_boundary:
                continue
            if edge_key not in edge_intervals:
                edge_intervals[edge_key] = []
            edge_intervals[edge_key].append(index_bounds)
    return edge_intervals


## copied from `plot_div_b_dynamic_refinement.py`
def collect_merged_box_edges(
    *,
    box_layout: SlicedBoxLayout,
) -> dict[int, list[MergedBoxEdge]]:
    """Merge box outlines into unique edges per level; a finer level claims any stretch it shares with a coarser one."""
    claimed_intervals: dict[tuple[int, int], list[tuple[int, int]]] = {}
    merged_box_edges_by_level: dict[int, list[MergedBoxEdge]] = {}
    levels_in_slice = {_refined_box.amr_level for _refined_box in box_layout.refined_boxes}
    for amr_level in sorted(levels_in_slice, reverse=True):
        edge_intervals = collect_box_edge_intervals(
            box_layout=box_layout,
            amr_level=amr_level,
        )
        level_merged_box_edges = []
        for edge_key, intervals in edge_intervals.items():
            merged_intervals = merge_index_intervals(intervals)
            previously_claimed_intervals = claimed_intervals.get(edge_key, [])
            unclaimed_intervals = subtract_index_intervals(
                intervals=merged_intervals,
                removed_intervals=previously_claimed_intervals,
            )
            for index_bounds in unclaimed_intervals:
                merged_box_edge = MergedBoxEdge(
                    along_axis=edge_key[0],
                    fixed_index=edge_key[1],
                    index_bounds=index_bounds,
                )
                level_merged_box_edges.append(merged_box_edge)
            claimed_intervals[edge_key] = merge_index_intervals(
                previously_claimed_intervals + merged_intervals,
            )
        merged_box_edges_by_level[amr_level] = level_merged_box_edges
    return merged_box_edges_by_level


##
## === PANEL FUNCTIONS
##


## copied from `plot_div_b_dynamic_refinement.py`
def draw_merged_box_edges(
    *,
    panel: manage_figure.Panel,
    box_layout: SlicedBoxLayout,
    level_palette: color_palettes.ColorPalette,
) -> None:
    cell_widths = [
        (AXIS_BOUNDS[_axis][1] - AXIS_BOUNDS[_axis][0]) / box_layout.fine_grid_resolution[_axis]
        for _axis in (0, 1)
    ]
    merged_box_edges_by_level = collect_merged_box_edges(box_layout=box_layout)
    for amr_level, merged_box_edges in merged_box_edges_by_level.items():
        line_segments = []
        for merged_box_edge in merged_box_edges:
            along_axis = merged_box_edge.along_axis
            normal_axis = 1 - along_axis
            normal_axis_min = AXIS_BOUNDS[normal_axis][0]
            along_axis_min = AXIS_BOUNDS[along_axis][0]
            fixed_coordinate = normal_axis_min + merged_box_edge.fixed_index * cell_widths[normal_axis]
            start_coordinate = along_axis_min + merged_box_edge.index_bounds[0] * cell_widths[along_axis]
            end_coordinate = along_axis_min + merged_box_edge.index_bounds[1] * cell_widths[along_axis]
            if along_axis == 0:
                line_segment = [(start_coordinate, fixed_coordinate), (end_coordinate, fixed_coordinate)]
            else:
                line_segment = [(fixed_coordinate, start_coordinate), (fixed_coordinate, end_coordinate)]
            line_segments.append(line_segment)
        line_collection = mpl_collections.LineCollection(
            segments=line_segments,
            colors=[level_palette.get_color(amr_level)],
            linestyles=BOX_EDGE_LINESTYLE,
            linewidths=BOX_EDGE_LINEWIDTH_PT,
        )
        panel.add_collection(
            collection=line_collection,
            autolim=False,
        )


## copied from `plot_div_b_dynamic_refinement.py`, anchored at the top-left corner
def add_level_legend(
    *,
    panel: manage_figure.Panel,
    level_palette: color_palettes.ColorPalette,
    refined_levels: list[int],
) -> None:
    text_size_params = style_figure.get_figure_params().text_size_params
    level_handles = [
        mpl_lines.Line2D(
            xdata=[],
            ydata=[],
            color=level_palette.get_color(_amr_level),
            linestyle=BOX_EDGE_LINESTYLE,
            linewidth=BOX_EDGE_LINEWIDTH_PT,
            label=rf"level {_amr_level}",
        ) for _amr_level in refined_levels
    ]
    panel.legend(
        handles=level_handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        frameon=False,
        fontsize=text_size_params.legend_size_pt - 1.0,
    )


## adapted from `plot_slice_panel` in `plot_div_b_dynamic_refinement.py`: one panel, plain time label
def plot_frame(
    *,
    panel: manage_figure.Panel,
    problem_setup: ProblemSetup,
    field_slice: slices.FieldSlice,
    scaled_divb_2d: numpy_typing.NDArray[numpy.floating],
    box_layout: SlicedBoxLayout,
    palette_config: add_color.DivergingPaletteConfig,
    colorbar_bounds: bounds_types.IncreasingBounds,
    level_palette: color_palettes.ColorPalette,
    refined_levels: list[int],
) -> None:
    figure_params = style_figure.get_figure_params()
    artist_params = figure_params.artist_params
    text_size_params = figure_params.text_size_params
    plot_data.plot_2d_array(
        panel=panel,
        array_2d=scaled_divb_2d,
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
    draw_merged_box_edges(
        panel=panel,
        box_layout=box_layout,
        level_palette=level_palette,
    )
    loop_center = compute_loop_center_at_time(
        problem_setup=problem_setup,
        sim_time=field_slice.sim_time,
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
    annotate_panel.add_text(
        panel=panel,
        x_pos_fraction=0.5,
        y_pos_fraction=0.05,
        label=rf"$t / T = {field_slice.sim_time / problem_setup.period:.2f}$",
        x_alignment=box_positions.Positions.Center.Center,
        y_alignment=box_positions.Positions.Side.Bottom,
        text_size_pt=text_size_params.annotation_size_pt - 1.0,
    )
    add_level_legend(
        panel=panel,
        level_palette=level_palette,
        refined_levels=refined_levels,
    )
    panel.set_xlabel(r"$x_0$")
    panel.set_ylabel(r"$x_1$")
    panel.yaxis.set_major_locator(mpl_ticker.MultipleLocator(0.5))
    add_color.add_colorbar(
        panels=panel,
        palette=add_color.make_palette(
            config=palette_config,
            value_bounds=colorbar_bounds,
        ),
        label=r"$10^{16} \ (\nabla \cdot \vec{b})$",
        colorbar_side="top",
        colorbar_gap_pt=figure_params.figure_layout.panel_gaps.row_pt / 2.0,
        label_gap_pt=figure_params.frame_params.axis_label_gap_pt * 2.0,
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
    advection_angle = numpy.arctan2(3.0, 2.0)
    problem_setup = ProblemSetup(
        initial_position=(0.0, 0.0),
        direction=(numpy.sin(advection_angle), numpy.cos(advection_angle)),
        period=(AXIS_BOUNDS[0][1] - AXIS_BOUNDS[0][0]) / numpy.sin(advection_angle),
        radius=0.5,
    )
    slice_glob = "magnetic_divergence-slice=x_2-index=*-native_slice.npz"
    slice_paths = sorted(EXTRACTED_DIR.glob(slice_glob))
    if not slice_paths:
        raise FileNotFoundError(f"no slice matching `{slice_glob}` found in: {EXTRACTED_DIR}.")
    field_slice_series = [slices.FieldSlice.load_from_file(file_path=_path) for _path in slice_paths]
    field_slice_series = sorted(field_slice_series, key=lambda _field_slice: _field_slice.sim_time)
    scaled_divb_fields = [_field_slice.sarray_2d / 1.0e-16 for _field_slice in field_slice_series]
    colorbar_bounds = compute_symmetric_bounds(fields=scaled_divb_fields)
    box_layouts = [load_box_layout(field_slice=_field_slice) for _field_slice in field_slice_series]
    finest_level = max(_box_layout.finest_level for _box_layout in box_layouts)
    refined_levels = list(
        range(
            1,
            finest_level + 1,
        ),
    )
    level_palette = add_color.make_palette(
        config=add_color.SequentialPaletteConfig(
            palette_name="cmr.dusk_r",
            palette_bounds=bounds_types.IncreasingBounds(
                lower=0.25,
                upper=0.65,
            ),
        ),
        value_bounds=bounds_types.IncreasingBounds(
            lower=float(refined_levels[0]),
            upper=float(refined_levels[-1]),
        ),
    )
    palette_config = add_color.DivergingPaletteConfig(
        mid_value=0.0,
        palette_name="cmr.prinsenvlag",
        palette_bounds=bounds_types.IncreasingBounds(
            lower=0.15,
            upper=0.85,
        ),
    )
    for _frame_index, _field_slice in enumerate(field_slice_series):
        figure, panel = manage_figure.create_figure(
            panel_aspect_ratio=3.0 / 2.0,
            figure_layout=style_figure.FigureLayout(
                figure_width=paper_style.column_width(fraction=1.0),
            ),
        )
        plot_frame(
            panel=panel,
            problem_setup=problem_setup,
            field_slice=_field_slice,
            scaled_divb_2d=scaled_divb_fields[_frame_index],
            box_layout=box_layouts[_frame_index],
            palette_config=palette_config,
            colorbar_bounds=colorbar_bounds,
            level_palette=level_palette,
            refined_levels=refined_levels,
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
