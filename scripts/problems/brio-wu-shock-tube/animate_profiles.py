## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

## third-party
import numpy
from numpy import typing as numpy_typing

## personal
from jormi.ww_fields import cartesian_axes
from jormi.ww_io import manage_io
from jormi.ww_plots import (
    annotate_panel,
    manage_figure,
    style_figure,
)
from jormi.ww_types import box_positions
from ww_quokka_sims.sim_io.field_diagnostics import profiles as profile_models

## local
from local_helpers import paper_style, shock_tubes

##
## === DATA STRUCTURES
##


## copied from `plot_scheme_comparison.py`
@dataclass(frozen=True)
class ShockTubeProfiles:
    density: shock_tubes.ProfileArrays
    pressure: shock_tubes.ProfileArrays
    pressure_ratio: shock_tubes.ProfileArrays
    velocity_x0: shock_tubes.ProfileArrays
    velocity_x1: shock_tubes.ProfileArrays
    magnetic_x1: shock_tubes.ProfileArrays


@dataclass(frozen=True)
class ProfileSnapshot:
    sim_time: float
    profiles: ShockTubeProfiles


@dataclass(frozen=True)
class PanelSpec:
    row_index: int
    col_index: int
    profile_name: str
    axis_label: str


##
## === CONSTANTS
##

## inputs and outputs
ROOT_DIR: Path = Path(__file__).parents[3]
EXTRACTED_DIR: Path = ROOT_DIR / "datasets/problems/brio-wu-shock-tube/num_cells=256/hlld/q26-b25-ppm_ep/quokka-astro/commit=9ae88e97c/extracted"
REFERENCE_EXTRACTED_DIR: Path = ROOT_DIR / "datasets/problems/brio-wu-shock-tube/num_cells=8192/hlld/q26-b25-ppm_ep/quokka-astro/commit=9ae88e97c/extracted"
FIGURE_DIR: Path = ROOT_DIR / "figures/problems/brio-wu-shock-tube"
MOVIE_PATH: Path = FIGURE_DIR / "profiles-num_cells=256.mp4"
FRAMES_DIR: Path = FIGURE_DIR / "profiles-num_cells=256-frames.gitignored"

## problem setup
DISCONTINUITY_POSITION: float = 0.5
ADIABATIC_INDEX: float = 2.0
## ww-quokka-sims derives pressure as (gamma - 1) e_int with gamma = 5/3, regardless of the run
EXTRACTION_ADIABATIC_INDEX: float = 5.0 / 3.0

## plotting details
PANEL_LAYOUT: tuple[PanelSpec, ...] = (
    PanelSpec(row_index=0, col_index=0, profile_name="density", axis_label=r"$\rho$"),
    PanelSpec(row_index=0, col_index=1, profile_name="pressure", axis_label=r"$p$"),
    PanelSpec(row_index=1, col_index=0, profile_name="velocity_x0", axis_label=r"$u_0$"),
    PanelSpec(row_index=1, col_index=1, profile_name="pressure_ratio", axis_label=r"$p / \rho$"),
    PanelSpec(row_index=2, col_index=0, profile_name="velocity_x1", axis_label=r"$u_1$"),
    PanelSpec(row_index=2, col_index=1, profile_name="magnetic_x1", axis_label=r"$b_1$"),
)
NUM_PANEL_ROWS: int = 3
AXIS_X_RANGE: tuple[float, float] = (-0.5, 0.5)
AXIS_Y_PADDING_FRACTION: float = 0.05
REFERENCE_PLOT_KWARGS: dict[str, Any] = {
    "color": "red",
    "linewidth": 0.9,
    "linestyle": "-",
    "zorder": 2,
}
SIM_PLOT_KWARGS: dict[str, Any] = {
    "color": "blue",
    "linestyle": "-",
    "zorder": 3,
}
FRAMES_PER_SECOND: int = 24

##
## === HELPER FUNCTIONS
##


def load_profile_snapshot(
    *,
    density_path: Path,
) -> ProfileSnapshot:
    """Load every quantity at the snapshot of `density_path`, shifted so the initial discontinuity sits at zero."""
    extracted_dir = density_path.parent
    index = density_path.stem.split("index=")[-1]
    density_profile = profile_models.ScalarFieldProfile.load_from_file(file_path=density_path)
    density = shock_tubes.ProfileArrays(
        position=density_profile.position,
        field_value=density_profile.field_value,
    )
    extracted_pressure = shock_tubes.load_scalar_profile(
        file_path=extracted_dir / f"pressure-axis=x_0-index={index}.json",
    )
    pressure = shock_tubes.ProfileArrays(
        position=extracted_pressure.position,
        field_value=extracted_pressure.field_value * (ADIABATIC_INDEX - 1.0) / (EXTRACTION_ADIABATIC_INDEX - 1.0),
    )
    velocity_path = extracted_dir / f"velocity-axis=x_0-index={index}.json"
    magnetic_path = extracted_dir / f"magnetic-axis=x_0-index={index}.json"
    unshifted_profiles = ShockTubeProfiles(
        density=density,
        pressure=pressure,
        pressure_ratio=shock_tubes.ProfileArrays(
            position=pressure.position,
            field_value=pressure.field_value / density.field_value,
        ),
        velocity_x0=shock_tubes.load_vector_profile_component(
            file_path=velocity_path,
            comp_axis=cartesian_axes.CartesianAxis_3D.X0,
        ),
        velocity_x1=shock_tubes.load_vector_profile_component(
            file_path=velocity_path,
            comp_axis=cartesian_axes.CartesianAxis_3D.X1,
        ),
        magnetic_x1=shock_tubes.load_vector_profile_component(
            file_path=magnetic_path,
            comp_axis=cartesian_axes.CartesianAxis_3D.X1,
        ),
    )
    return ProfileSnapshot(
        sim_time=float(density_profile.sim_time),
        profiles=shift_profiles(
            profiles=unshifted_profiles,
            shift=DISCONTINUITY_POSITION,
        ),
    )


def load_profile_series(
    *,
    extracted_dir: Path,
) -> list[ProfileSnapshot]:
    density_paths = sorted(extracted_dir.glob("density-axis=x_0-index=*.json"))
    if not density_paths:
        raise FileNotFoundError(f"no density profiles found in: {extracted_dir}.")
    profile_series = [load_profile_snapshot(density_path=_density_path) for _density_path in density_paths]
    return sorted(profile_series, key=lambda _snapshot: _snapshot.sim_time)


## copied from `plot_scheme_comparison.py`
def shift_profiles(
    *,
    profiles: ShockTubeProfiles,
    shift: float,
) -> ShockTubeProfiles:

    def _shifted(
        component: shock_tubes.ProfileArrays,
    ) -> shock_tubes.ProfileArrays:
        return shock_tubes.ProfileArrays(
            position=component.position - shift,
            field_value=component.field_value,
        )

    return ShockTubeProfiles(
        density=_shifted(profiles.density),
        pressure=_shifted(profiles.pressure),
        pressure_ratio=_shifted(profiles.pressure_ratio),
        velocity_x0=_shifted(profiles.velocity_x0),
        velocity_x1=_shifted(profiles.velocity_x1),
        magnetic_x1=_shifted(profiles.magnetic_x1),
    )


## copied from `plot_scheme_comparison.py`
def compute_moving_average(
    values: numpy_typing.NDArray[numpy.floating],
    *,
    window_width: int = 35,
) -> numpy_typing.NDArray[numpy.floating]:
    averaging_kernel = numpy.ones(window_width) / window_width
    pad_width = window_width // 2
    padded_values = numpy.pad(
        array=values,
        pad_width=pad_width,
        mode="edge",
    )
    smoothed_values = numpy.convolve(
        a=padded_values,
        v=averaging_kernel,
        mode="same",
    )
    return smoothed_values[pad_width:pad_width + len(values)]


## copied from `plot_scheme_comparison.py`
def compute_smoothed_profiles(
    *,
    profiles: ShockTubeProfiles,
) -> ShockTubeProfiles:
    """
    The 8192-cell reference solution is used as an exact solution, however, it carries small-scale ringing
    near discontinuities. We attempt to remove this with smoothing kernal that has a (default) window small
    enough to only smooth-out the ringing (scales smaller than the window), and leaves the structure of the
    discontinuities, unaffected.
    """
    return ShockTubeProfiles(
        density=shock_tubes.ProfileArrays(
            position=profiles.density.position,
            field_value=compute_moving_average(profiles.density.field_value),
        ),
        pressure=shock_tubes.ProfileArrays(
            position=profiles.pressure.position,
            field_value=compute_moving_average(profiles.pressure.field_value),
        ),
        pressure_ratio=shock_tubes.ProfileArrays(
            position=profiles.pressure_ratio.position,
            field_value=compute_moving_average(profiles.pressure_ratio.field_value),
        ),
        velocity_x0=shock_tubes.ProfileArrays(
            position=profiles.velocity_x0.position,
            field_value=compute_moving_average(profiles.velocity_x0.field_value),
        ),
        velocity_x1=shock_tubes.ProfileArrays(
            position=profiles.velocity_x1.position,
            field_value=compute_moving_average(profiles.velocity_x1.field_value),
        ),
        magnetic_x1=shock_tubes.ProfileArrays(
            position=profiles.magnetic_x1.position,
            field_value=compute_moving_average(profiles.magnetic_x1.field_value),
        ),
    )


def load_reference_series(
    *,
    extracted_dir: Path,
) -> list[ProfileSnapshot]:
    return [
        ProfileSnapshot(
            sim_time=_snapshot.sim_time,
            profiles=compute_smoothed_profiles(profiles=_snapshot.profiles),
        ) for _snapshot in load_profile_series(extracted_dir=extracted_dir)
    ]


def find_closest_snapshot(
    *,
    profile_series: list[ProfileSnapshot],
    sim_time: float,
) -> ProfileSnapshot:
    return min(profile_series, key=lambda _snapshot: abs(_snapshot.sim_time - sim_time))


def compute_axis_y_ranges(
    *,
    profile_series: list[ProfileSnapshot],
) -> dict[str, tuple[float, float]]:
    """Fixed y-range per quantity over every snapshot, padded so curves never touch the frame."""
    axis_y_ranges = {}
    for _panel_spec in PANEL_LAYOUT:
        field_values = numpy.concatenate(
            [getattr(_snapshot.profiles, _panel_spec.profile_name).field_value for _snapshot in profile_series],
        )
        value_min = float(field_values.min())
        value_max = float(field_values.max())
        padding = AXIS_Y_PADDING_FRACTION * max(value_max - value_min, 1e-12)
        axis_y_ranges[_panel_spec.profile_name] = (value_min - padding, value_max + padding)
    return axis_y_ranges


##
## === PANEL FUNCTIONS
##


def plot_frame(
    *,
    panel_grid: manage_figure.PanelGrid,
    profile_snapshot: ProfileSnapshot,
    reference_snapshot: ProfileSnapshot,
    axis_y_ranges: dict[str, tuple[float, float]],
) -> None:
    for _panel_spec in PANEL_LAYOUT:
        panel = panel_grid[_panel_spec.row_index, _panel_spec.col_index]
        reference_profile = getattr(reference_snapshot.profiles, _panel_spec.profile_name)
        panel.plot(
            reference_profile.position,
            reference_profile.field_value,
            **REFERENCE_PLOT_KWARGS,
        )
        sim_profile = getattr(profile_snapshot.profiles, _panel_spec.profile_name)
        panel.plot(
            sim_profile.position,
            sim_profile.field_value,
            **SIM_PLOT_KWARGS,
        )
        panel.set_xlim(AXIS_X_RANGE)
        panel.set_ylim(axis_y_ranges[_panel_spec.profile_name])
        panel.set_ylabel(_panel_spec.axis_label)
    annotate_panel.add_text(
        panel=panel_grid[0, 0],
        x_pos_fraction=0.95,
        y_pos_fraction=0.925,
        label=rf"$t = {profile_snapshot.sim_time:.3f}$",
        x_alignment=box_positions.Positions.Side.Right,
        y_alignment=box_positions.Positions.Side.Top,
    )
    panel_grid[NUM_PANEL_ROWS - 1, 0].set_xlabel(r"$x_0 - x_\mathrm{shock}$")
    panel_grid[NUM_PANEL_ROWS - 1, 1].set_xlabel(r"$x_0 - x_\mathrm{shock}$")
    for _panel in panel_grid[:, 1]:
        _panel.tick_params(
            axis="y",
            which="both",
            left=True,
            right=True,
            labelleft=False,
            labelright=True,
        )
        _panel.yaxis.set_label_position("right")


##
## === PROGRAM MAIN
##


def main() -> None:
    paper_style.setup_plotting_script()
    manage_io.create_directory(
        directory=FRAMES_DIR,
        verbose=False,
    )
    profile_series = load_profile_series(extracted_dir=EXTRACTED_DIR)
    reference_series = load_reference_series(extracted_dir=REFERENCE_EXTRACTED_DIR)
    axis_y_ranges = compute_axis_y_ranges(profile_series=profile_series)
    for _frame_index, _profile_snapshot in enumerate(profile_series):
        reference_snapshot = find_closest_snapshot(
            profile_series=reference_series,
            sim_time=_profile_snapshot.sim_time,
        )
        figure, panel_grid = manage_figure.create_figure(
            num_panel_cols=2,
            num_panel_rows=NUM_PANEL_ROWS,
            panel_aspect_ratio=3.0 / 2.0,
            panel_row_gap_pt=5.0,
            figure_layout=style_figure.FigureLayout(
                figure_width=paper_style.page_width(fraction=0.85),
            ),
            share_x_axis=True,
        )
        plot_frame(
            panel_grid=panel_grid,
            profile_snapshot=_profile_snapshot,
            reference_snapshot=reference_snapshot,
            axis_y_ranges=axis_y_ranges,
        )
        manage_figure.save_figure(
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
