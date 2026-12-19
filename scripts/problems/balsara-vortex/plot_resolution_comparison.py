## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
import tomllib

from pathlib import Path

## third-party
import numpy

from numpy import typing as numpy_typing

## personal
from huginn import manage_log
from jormi.ww_arrays import guard_nonfinite_values, mask_2d_arrays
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
## === CONSTANTS
##

## inputs and outputs
ROOT_DIR = Path(__file__).parents[3]
DATASET_DIR = ROOT_DIR / "datasets/problems/balsara-vortex"
FIGURE_PATH = ROOT_DIR / "figures/problems/balsara-vortex/resolution-comparison.png"
NUM_CELLS_LEFT = 64
NUM_CELLS_RIGHT = 128
FIELD_NAME = "magnetic_energy"

## problem setup; the vortex Mach number is read from each run
ADIABATIC_INDEX = 5.0 / 3.0
BACKGROUND_PRESSURE = 1.0
BACKGROUND_DENSITY = 1.0

## plotting details
AXIS_BOUNDS: tuple[tuple[float, float], tuple[float, float]] = ((-5.0, 5.0), (-5.0, 5.0))
NUM_ORBITS = 3

##
## === HELPER FUNCTIONS
##


def find_slice_paths(
    *,
    data_dir: Path,
    field_name: str,
) -> dict[int, Path]:
    """Slice paths for one field, keyed by snapshot index in ascending order."""
    dataset_slice_glob = f"{field_name}-slice=x_2-index=*.npz"
    slice_paths = {
        int(_path.stem.split("index=")[-1].split("-")[0]): _path
        for _path in data_dir.glob(dataset_slice_glob)
    }
    if not slice_paths:
        raise FileNotFoundError(f"no slice matching `{dataset_slice_glob}` found in: {data_dir}.")
    return dict(sorted(slice_paths.items()))


def load_slice(
    *,
    data_dir: Path,
    field_name: str,
    snapshot_index: int,
) -> numpy_typing.NDArray[numpy.floating]:
    slice_paths = find_slice_paths(
        data_dir=data_dir,
        field_name=field_name,
    )
    if snapshot_index not in slice_paths:
        raise FileNotFoundError(f"no `{field_name}` slice at snapshot index {snapshot_index} in: {data_dir}.")
    return numpy.load(slice_paths[snapshot_index])["sarray_2d"]


def compute_centroid_position(
    *,
    array_2d: numpy_typing.NDArray[numpy.floating],
    axis_ranges: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[float, float]:
    """Mass-weighted centroid of a positive-definite field, in physical (x, y) units."""
    num_rows, num_cols = array_2d.shape
    cell_size_x = (axis_ranges[0][1] - axis_ranges[0][0]) / num_cols
    cell_size_y = (axis_ranges[1][1] - axis_ranges[1][0]) / num_rows
    x_coords = axis_ranges[0][0] + cell_size_x * (numpy.arange(num_cols) + 0.5)
    y_coords = axis_ranges[1][0] + cell_size_y * (numpy.arange(num_rows) + 0.5)
    x_grid, y_grid = numpy.meshgrid(x_coords, y_coords)
    total = array_2d.sum()
    return (
        float((x_grid * array_2d).sum() / total),
        float((y_grid * array_2d).sum() / total),
    )


def recenter_via_periodic_shift(
    *,
    array_2d: numpy_typing.NDArray[numpy.floating],
    axis_ranges: tuple[tuple[float, float], tuple[float, float]],
) -> numpy_typing.NDArray[numpy.floating]:
    """
    Undo a small, uniform positional drift by applying a sub-pixel periodic shift.

    While the advecting vortex travels an exact integer number of domain-lengths, and therefore
    returns to its starting position, there is a small residual offset due to numerical dispersion effects,
    which we remove via a Fourier-space shift, which is exact for periodic, band-limited data.
    """
    centroid_x, centroid_y = compute_centroid_position(
        array_2d=array_2d,
        axis_ranges=axis_ranges,
    )
    num_rows, num_cols = array_2d.shape
    cell_size_x = (axis_ranges[0][1] - axis_ranges[0][0]) / num_cols
    cell_size_y = (axis_ranges[1][1] - axis_ranges[1][0]) / num_rows
    shift_in_cells_x = -centroid_x / cell_size_x
    shift_in_cells_y = -centroid_y / cell_size_y
    freq_x = numpy.fft.fftfreq(num_cols)
    freq_y = numpy.fft.fftfreq(num_rows)
    phase_ramp = numpy.exp(
        -2.0j * numpy.pi * (freq_x[None, :] * shift_in_cells_x + freq_y[:, None] * shift_in_cells_y),
    )
    return numpy.fft.ifft2(numpy.fft.fft2(array_2d) * phase_ramp).real


def compute_drift_speed(
    *,
    data_dir: Path,
) -> float:
    sim_params_path = data_dir.parent / "sim_params.toml"
    with sim_params_path.open("rb") as file:
        sim_params = tomllib.load(file)
    sound_speed = numpy.sqrt(ADIABATIC_INDEX * BACKGROUND_PRESSURE / BACKGROUND_DENSITY)
    vortex_speed = sim_params["setup"]["vortex_Mach"] * sound_speed
    return vortex_speed / numpy.sqrt(2.0)


def compute_rotational_kinetic_energy(
    *,
    data_dir: Path,
    snapshot_index: int,
    drift_speed: float,
) -> float:
    density = load_slice(
        data_dir=data_dir,
        field_name="density",
        snapshot_index=snapshot_index,
    )
    velocity_x0 = load_slice(
        data_dir=data_dir,
        field_name="velocity-comp=x_0",
        snapshot_index=snapshot_index,
    )
    velocity_x1 = load_slice(
        data_dir=data_dir,
        field_name="velocity-comp=x_1",
        snapshot_index=snapshot_index,
    )
    rotational_speed_squared = (velocity_x0 - drift_speed)**2 + (velocity_x1 - drift_speed)**2
    return float(numpy.sum(0.5 * density * rotational_speed_squared))


def estimate_energy_conservation_per_orbit(
    *,
    initial_energy: float,
    final_energy: float,
) -> float:
    """
    Per-orbit fraction of the initial (volume-integrated) energy retained.

    Energy loss compounds geometrically orbit-to-orbit, so the per-orbit rate is the `NUM_ORBITS`-th
    root of the total retained fraction, not that total fraction divided by `NUM_ORBITS`.
    """
    return (final_energy / initial_energy)**(1.0 / NUM_ORBITS)


def plot_slice_quadrants(
    *,
    top_left: numpy_typing.NDArray[numpy.floating],
    top_right: numpy_typing.NDArray[numpy.floating],
    bottom_left: numpy_typing.NDArray[numpy.floating],
    bottom_right: numpy_typing.NDArray[numpy.floating],
) -> numpy_typing.NDArray[numpy.floating]:
    num_rows, num_cols = top_left.shape
    Corner = box_positions.Positions.Corner
    composite = numpy.zeros_like(top_left)
    for array_2d, anchor in (
        (top_left, Corner.TopLeft),
        (top_right, Corner.TopRight),
        (bottom_left, Corner.BottomLeft),
        (bottom_right, Corner.BottomRight),
    ):
        mask = mask_2d_arrays.QuadrantMasks2D.get_mask(
            num_rows=num_rows,
            num_cols=num_cols,
            anchor=anchor,
        )
        composite = numpy.where(mask, array_2d, composite)
    return composite


def add_reference_circle_and_drift_arrow(
    *,
    panel: manage_figure.Panel,
    radius: float,
) -> None:
    """Draw the reference circle and the drift-direction arrow, both anchored to `radius`."""
    figure_params = style_figure.get_figure_params()
    artist_params = figure_params.artist_params
    text_size_params = figure_params.text_size_params
    theme_params = figure_params.theme_params
    theta = numpy.linspace(0.0, 2.0 * numpy.pi, 200)
    panel.plot(
        radius * numpy.cos(theta),
        radius * numpy.sin(theta),
        color=theme_params.foreground_color,
        linestyle="--",
    )
    direction_component = 1.0 / numpy.sqrt(2.0)
    arrow_start_radius = radius
    arrow_end_radius = radius + 1.25
    label_anchor_radius = radius + 0.2
    label_anchor = label_anchor_radius * direction_component
    label_offset = 0.35
    drift_label_offset = label_offset + 0.25
    panel.annotate(
        text="",
        xy=(arrow_end_radius * direction_component, arrow_end_radius * direction_component),
        xytext=(arrow_start_radius * direction_component, arrow_start_radius * direction_component),
        arrowprops={
            "arrowstyle": "-|>",
            "color": theme_params.foreground_color,
            "linestyle": "-",
            "linewidth": artist_params.line_width_pt,
            "mutation_scale": text_size_params.annotation_size_pt,
            "shrinkA": 0.0,
            "shrinkB": 0.0,
        },
    )
    panel.text(
        label_anchor - drift_label_offset,
        label_anchor + drift_label_offset,
        "drift\ndirection",
        ha="left",
        va="center",
        multialignment="left",
        rotation=45.0,
        rotation_mode="anchor",
        fontsize=text_size_params.annotation_size_pt,
        color=theme_params.foreground_color,
    )
    panel.text(
        label_anchor + label_offset,
        label_anchor - label_offset,
        r"$\mathcal{M} = 0.01$",
        ha="left",
        va="center",
        rotation=45.0,
        rotation_mode="anchor",
        fontsize=text_size_params.annotation_size_pt,
        color=theme_params.foreground_color,
    )


##
## === PROGRAM MAIN
##


def main() -> None:
    paper_style.setup_plotting_script()
    figure_params = style_figure.get_figure_params()
    frame_params = figure_params.frame_params
    panel_gaps = figure_params.figure_layout.panel_gaps
    text_size_params = figure_params.text_size_params
    theme_params = figure_params.theme_params
    palette_name = "cmr.horizon_r"
    palette_bounds = bounds_types.IncreasingBounds(
        lower=0.0,
        upper=1.0,
    )
    value_bounds = bounds_types.IncreasingBounds(
        lower=-10.0,
        upper=-3.5,
    )
    colorbar_label = r"$\log_{10}[b^2 / 2]$"
    manage_io.create_directory(
        directory=FIGURE_PATH.parent,
        verbose=False,
    )
    data_dirs_lookup = {
        num_cells: DATASET_DIR / f"num_cells={num_cells}/q26-b25-ppm_ep/extracted"
        for num_cells in (NUM_CELLS_LEFT, NUM_CELLS_RIGHT)
    }
    snapshot_indices_lookup = {
        num_cells: list(find_slice_paths(
            data_dir=data_dir,
            field_name=FIELD_NAME,
        ))
        for num_cells, data_dir in data_dirs_lookup.items()
    }
    highest_resolution = max(NUM_CELLS_LEFT, NUM_CELLS_RIGHT)
    first_snapshot_lookup = {
        num_cells:
        plot_slices.upsample_slice(
            array_2d=load_slice(
                data_dir=data_dir,
                field_name=FIELD_NAME,
                snapshot_index=snapshot_indices_lookup[num_cells][0],
            ),
            target_num_cells=highest_resolution,
        )
        for num_cells, data_dir in data_dirs_lookup.items()
    }
    final_snapshot_lookup = {
        num_cells:
        plot_slices.upsample_slice(
            array_2d=recenter_via_periodic_shift(
                array_2d=load_slice(
                    data_dir=data_dir,
                    field_name=FIELD_NAME,
                    snapshot_index=snapshot_indices_lookup[num_cells][-1],
                ),
                axis_ranges=AXIS_BOUNDS,
            ),
            target_num_cells=highest_resolution,
        )
        for num_cells, data_dir in data_dirs_lookup.items()
    }
    energy_conservation_lookup = {}
    for num_cells, data_dir in data_dirs_lookup.items():
        first_snapshot_index = snapshot_indices_lookup[num_cells][0]
        final_snapshot_index = snapshot_indices_lookup[num_cells][-1]
        drift_speed = compute_drift_speed(data_dir=data_dir)
        initial_magnetic_energy = load_slice(
            data_dir=data_dir,
            field_name=FIELD_NAME,
            snapshot_index=first_snapshot_index,
        )
        final_magnetic_energy = load_slice(
            data_dir=data_dir,
            field_name=FIELD_NAME,
            snapshot_index=final_snapshot_index,
        )
        magnetic_conservation = estimate_energy_conservation_per_orbit(
            initial_energy=float(numpy.sum(initial_magnetic_energy)),
            final_energy=float(numpy.sum(final_magnetic_energy)),
        )
        kinetic_conservation = estimate_energy_conservation_per_orbit(
            initial_energy=compute_rotational_kinetic_energy(
                data_dir=data_dir,
                snapshot_index=first_snapshot_index,
                drift_speed=drift_speed,
            ),
            final_energy=compute_rotational_kinetic_energy(
                data_dir=data_dir,
                snapshot_index=final_snapshot_index,
                drift_speed=drift_speed,
            ),
        )
        energy_conservation_lookup[num_cells] = magnetic_conservation
        manage_log.log_note(
            text=(
                f"N = {num_cells}: retains {100.0 * kinetic_conservation:.2f}% of its rotational kinetic"
                f" and {100.0 * magnetic_conservation:.2f}% of its magnetic energy per orbit"
            ),
        )
    composite = plot_slice_quadrants(
        top_left=final_snapshot_lookup[NUM_CELLS_LEFT],
        top_right=final_snapshot_lookup[NUM_CELLS_RIGHT],
        bottom_left=first_snapshot_lookup[NUM_CELLS_LEFT],
        bottom_right=first_snapshot_lookup[NUM_CELLS_RIGHT],
    )
    figure, panel = manage_figure.create_figure(
        panel_aspect_ratio=1.0,
        figure_layout=style_figure.FigureLayout(
            figure_width=paper_style.column_width(fraction=1.0),
        ),
    )
    plot_data.plot_2d_array(
        panel=panel,
        array_2d=guard_nonfinite_values.compute_safe_log10(composite),
        array_axes=plot_data.ArrayAxes(
            data_format="ij",
            axis0_bounds=bounds_types.StrictlyIncreasingBounds(
                lower=AXIS_BOUNDS[0][0],
                upper=AXIS_BOUNDS[0][1],
            ),
            axis1_bounds=bounds_types.StrictlyIncreasingBounds(
                lower=AXIS_BOUNDS[1][0],
                upper=AXIS_BOUNDS[1][1],
            ),
        ),
        colorbar_bounds=value_bounds,
        palette_config=add_color.SequentialPaletteConfig(
            palette_name=palette_name,
            palette_bounds=palette_bounds,
        ),
        add_colorbar=False,
    )
    panel.axhline(
        0.0,
        color=theme_params.foreground_color,
        linewidth=frame_params.line_width_pt,
    )
    panel.axvline(
        0.0,
        color=theme_params.foreground_color,
        linewidth=frame_params.line_width_pt,
    )
    add_reference_circle_and_drift_arrow(
        panel=panel,
        radius=2.0,
    )
    panel.set_xticks([])
    panel.set_yticks([])
    for x_pos, num_cells in (
        (0.025, NUM_CELLS_LEFT),
        (0.975, NUM_CELLS_RIGHT),
    ):
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=x_pos,
            y_pos_fraction=0.965,
            label=rf"${num_cells}^2$",
            x_alignment=box_positions.Positions.Side.Left
            if x_pos < 0.5 else box_positions.Positions.Side.Right,
            y_alignment=box_positions.Positions.Side.Top,
            text_size_pt=text_size_params.axis_label_size_pt,
        )
    for x_pos, num_cells in ((0.025, NUM_CELLS_LEFT), (0.975, NUM_CELLS_RIGHT)):
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=x_pos,
            y_pos_fraction=0.025,
            label=f"conserves\n{100.0 * energy_conservation_lookup[num_cells]:.1f}\\% / orbit",
            x_alignment=(
                box_positions.Positions.Side.Left if x_pos < 0.5 else box_positions.Positions.Side.Right
            ),
            y_alignment=box_positions.Positions.Side.Bottom,
        )
    panel.text(
        0.5,
        1.02,
        "initial profile",
        transform=panel.transAxes,
        ha="center",
        va="bottom",
        fontsize=text_size_params.axis_label_size_pt,
        color=theme_params.foreground_color,
    )
    panel.text(
        0.5,
        -0.02,
        f"profile after {NUM_ORBITS} orbits",
        transform=panel.transAxes,
        ha="center",
        va="top",
        fontsize=text_size_params.axis_label_size_pt,
        color=theme_params.foreground_color,
    )
    palette = add_color.make_palette(
        config=add_color.SequentialPaletteConfig(
            palette_name=palette_name,
            palette_bounds=palette_bounds,
        ),
        value_bounds=value_bounds,
    )
    add_color.add_colorbar(
        panels=panel,
        palette=palette,
        label=colorbar_label,
        colorbar_side="right",
        colorbar_gap_pt=panel_gaps.col_pt / 2.0,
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
