## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from pathlib import Path

## third-party
import numpy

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
    velocity_x0: shock_tubes.ProfileArrays
    velocity_x1: shock_tubes.ProfileArrays
    velocity_x2: shock_tubes.ProfileArrays
    magnetic_x1: shock_tubes.ProfileArrays
    magnetic_x2: shock_tubes.ProfileArrays
    total_energy: shock_tubes.ProfileArrays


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
EXTRACTED_DIR: Path = ROOT_DIR / "datasets/problems/ryu-jones-2a-shock-tube/num_cells=512/hlld/q26-b25-ppm_ep/quokka-astro/commit=9ae88e97c/extracted"
FIGURE_DIR: Path = ROOT_DIR / "figures/problems/ryu-jones-2a-shock-tube"
MOVIE_PATH: Path = FIGURE_DIR / "profiles-num_cells=512.mp4"
FRAMES_DIR: Path = FIGURE_DIR / "profiles-num_cells=512-frames.gitignored"

## problem setup
DISCONTINUITY_POSITION: float = 0.5

## plotting details
PANEL_LAYOUT: tuple[PanelSpec, ...] = (
    PanelSpec(row_index=0, col_index=0, profile_name="density", axis_label=r"$\rho$"),
    PanelSpec(row_index=0, col_index=1, profile_name="pressure", axis_label=r"$p$"),
    PanelSpec(row_index=1, col_index=0, profile_name="velocity_x0", axis_label=r"$u_0$"),
    PanelSpec(row_index=1, col_index=1, profile_name="total_energy", axis_label=r"$e_\mathrm{tot}$"),
    PanelSpec(row_index=2, col_index=0, profile_name="velocity_x1", axis_label=r"$u_1$"),
    PanelSpec(row_index=2, col_index=1, profile_name="magnetic_x1", axis_label=r"$b_1$"),
    PanelSpec(row_index=3, col_index=0, profile_name="velocity_x2", axis_label=r"$u_2$"),
    PanelSpec(row_index=3, col_index=1, profile_name="magnetic_x2", axis_label=r"$b_2$"),
)
NUM_PANEL_ROWS: int = 4
AXIS_Y_PADDING_FRACTION: float = 0.05
LINE_COLOR: str = "black"
LINE_WIDTH: float = 0.9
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
    velocity_path = extracted_dir / f"velocity-axis=x_0-index={index}.json"
    magnetic_path = extracted_dir / f"magnetic-axis=x_0-index={index}.json"
    unshifted_profiles = ShockTubeProfiles(
        density=shock_tubes.ProfileArrays(
            position=density_profile.position,
            field_value=density_profile.field_value,
        ),
        pressure=shock_tubes.load_scalar_profile(
            file_path=extracted_dir / f"pressure-axis=x_0-index={index}.json",
        ),
        velocity_x0=shock_tubes.load_vector_profile_component(
            file_path=velocity_path,
            comp_axis=cartesian_axes.CartesianAxis_3D.X0,
        ),
        velocity_x1=shock_tubes.load_vector_profile_component(
            file_path=velocity_path,
            comp_axis=cartesian_axes.CartesianAxis_3D.X1,
        ),
        velocity_x2=shock_tubes.load_vector_profile_component(
            file_path=velocity_path,
            comp_axis=cartesian_axes.CartesianAxis_3D.X2,
        ),
        magnetic_x1=shock_tubes.load_vector_profile_component(
            file_path=magnetic_path,
            comp_axis=cartesian_axes.CartesianAxis_3D.X1,
        ),
        magnetic_x2=shock_tubes.load_vector_profile_component(
            file_path=magnetic_path,
            comp_axis=cartesian_axes.CartesianAxis_3D.X2,
        ),
        total_energy=shock_tubes.load_scalar_profile(
            file_path=extracted_dir / f"total_energy-axis=x_0-index={index}.json",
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
        velocity_x0=_shifted(profiles.velocity_x0),
        velocity_x1=_shifted(profiles.velocity_x1),
        velocity_x2=_shifted(profiles.velocity_x2),
        magnetic_x1=_shifted(profiles.magnetic_x1),
        magnetic_x2=_shifted(profiles.magnetic_x2),
        total_energy=_shifted(profiles.total_energy),
    )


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
    axis_y_ranges: dict[str, tuple[float, float]],
) -> None:
    for _panel_spec in PANEL_LAYOUT:
        panel = panel_grid[_panel_spec.row_index, _panel_spec.col_index]
        profile = getattr(profile_snapshot.profiles, _panel_spec.profile_name)
        panel.plot(
            profile.position,
            profile.field_value,
            color=LINE_COLOR,
            linewidth=LINE_WIDTH,
            linestyle="-",
        )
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
    axis_y_ranges = compute_axis_y_ranges(profile_series=profile_series)
    for _frame_index, _profile_snapshot in enumerate(profile_series):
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
