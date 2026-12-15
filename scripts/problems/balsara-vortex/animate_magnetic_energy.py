## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
import tomllib

from dataclasses import dataclass
from pathlib import Path

## third-party
import numpy

from numpy import typing as numpy_typing

## personal
from jormi.ww_arrays import compute_array_stats
from jormi.ww_io import manage_io
from jormi.ww_plots import (
    add_color,
    annotate_panel,
    manage_figure,
    plot_data,
    style_figure,
)
from jormi.ww_types import box_positions

## local
from local_helpers import paper_style

##
## === DATA STRUCTURES
##


@dataclass(frozen=True)
class VortexRun:
    extracted_dir: Path
    movie_name: str
    value_range: tuple[float, float]


##
## === CONSTANTS
##

## inputs and outputs
ROOT_DIR: Path = Path(__file__).parents[3]
DATASET_DIR: Path = ROOT_DIR / "datasets/problems/balsara-vortex"
FIGURE_DIR: Path = ROOT_DIR / "figures/problems/balsara-vortex"
FIELD_NAME: str = "magnetic_energy"
RUN_TAIL: str = "q26-b25-ppm_ep/quokka-astro/commit=9ae88e97c/extracted"
VORTEX_RUNS: tuple[VortexRun, ...] = (
    VortexRun(
        extracted_dir=DATASET_DIR / "num_cells=64" / RUN_TAIL,
        movie_name="magnetic-energy-num_cells=64-mach=0.01",
        value_range=(-10.0, -3.5),
    ),
    VortexRun(
        extracted_dir=DATASET_DIR / "num_cells=128" / RUN_TAIL,
        movie_name="magnetic-energy-num_cells=128-mach=0.01",
        value_range=(-10.0, -3.5),
    ),
    VortexRun(
        extracted_dir=DATASET_DIR / "mach=1-b_magn=1.29/num_cells=128" / RUN_TAIL,
        movie_name="magnetic-energy-num_cells=128-mach=1",
        value_range=(-5.8, 0.7),
    ),
)

## problem setup; the vortex Mach number is read from each run
ADIABATIC_INDEX: float = 5.0 / 3.0
BACKGROUND_PRESSURE: float = 1.0
BACKGROUND_DENSITY: float = 1.0
DOMAIN_WIDTH: float = 10.0

## plotting details
AXIS_BOUNDS: plot_data.AxisRanges = ((-5.0, 5.0), (-5.0, 5.0))
PALETTE_NAME: str = "cmr.horizon_r"
PALETTE_RANGE: tuple[float, float] = (0.0, 1.0)
COLORBAR_LABEL: str = r"$\log_{10}(b^2 / 2)$"
FRAMES_PER_SECOND: int = 24

##
## === HELPER FUNCTIONS
##


## copied from `plot_resolution_comparison.py`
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


def read_vortex_mach(
    *,
    data_dir: Path,
) -> float:
    sim_params_path = data_dir.parent / "sim_params.toml"
    with sim_params_path.open("rb") as file:
        sim_params = tomllib.load(file)
    return float(sim_params["setup"]["vortex_Mach"])


def compute_crossing_time(
    *,
    vortex_mach: float,
) -> float:
    """Time for the vortex to drift once across the periodic domain along its diagonal."""
    sound_speed = numpy.sqrt(ADIABATIC_INDEX * BACKGROUND_PRESSURE / BACKGROUND_DENSITY)
    drift_speed_per_axis = vortex_mach * sound_speed / numpy.sqrt(2.0)
    return DOMAIN_WIDTH / drift_speed_per_axis


def load_slice(
    *,
    slice_path: Path,
) -> tuple[float, numpy_typing.NDArray[numpy.floating]]:
    with numpy.load(slice_path) as data:
        return float(data["sim_time"]), data["sarray_2d"]


##
## === PANEL FUNCTIONS
##


def plot_frame(
    *,
    panel: manage_figure.Panel,
    array_2d: numpy_typing.NDArray[numpy.floating],
    value_range: tuple[float, float],
    num_crossings: float,
    vortex_mach: float,
) -> None:
    text_size_pt = style_figure.get_figure_params().text_size_params.axis_label_size_pt
    plot_data.plot_2d_array(
        panel=panel,
        array_2d=compute_array_stats.compute_safe_log10(array_2d),
        data_format="ij",
        axis_ranges=AXIS_BOUNDS,
        colorbar_range=value_range,
        palette_config=add_color.SequentialPaletteConfig(
            palette_name=PALETTE_NAME,
            palette_range=PALETTE_RANGE,
        ),
        add_colorbar=False,
    )
    panel.set_xticks([])
    panel.set_yticks([])
    num_cells = array_2d.shape[0]
    annotate_panel.add_text(
        panel=panel,
        x_pos_fraction=0.025,
        y_pos_fraction=0.965,
        label=rf"${num_cells}^2$, $\mathcal{{M}} = {vortex_mach:g}$",
        x_alignment=box_positions.Positions.Side.Left,
        y_alignment=box_positions.Positions.Side.Top,
        text_size_pt=text_size_pt,
    )
    annotate_panel.add_text(
        panel=panel,
        x_pos_fraction=0.025,
        y_pos_fraction=0.025,
        label=f"{num_crossings:.2f} domain crossings",
        x_alignment=box_positions.Positions.Side.Left,
        y_alignment=box_positions.Positions.Side.Bottom,
        text_size_pt=text_size_pt,
    )
    panel_gaps = style_figure.get_figure_params().figure_layout.panel_gaps
    add_color.add_colorbar(
        panels=panel,
        palette=add_color.make_palette(
            config=add_color.SequentialPaletteConfig(
                palette_name=PALETTE_NAME,
                palette_range=PALETTE_RANGE,
            ),
            value_range=value_range,
        ),
        label=COLORBAR_LABEL,
        colorbar_side="right",
        colorbar_gap_pt=panel_gaps.col_pt / 2.0,
    )


##
## === FIGURE FUNCTIONS
##


def animate_run(
    *,
    vortex_run: VortexRun,
) -> None:
    frames_dir = FIGURE_DIR / f"{vortex_run.movie_name}-frames.gitignored"
    manage_io.create_directory(
        directory=frames_dir,
        verbose=False,
    )
    vortex_mach = read_vortex_mach(data_dir=vortex_run.extracted_dir)
    crossing_time = compute_crossing_time(vortex_mach=vortex_mach)
    slice_paths = find_slice_paths(
        data_dir=vortex_run.extracted_dir,
        field_name=FIELD_NAME,
    )
    for _frame_index, _slice_path in enumerate(slice_paths.values()):
        sim_time, array_2d = load_slice(slice_path=_slice_path)
        figure, panel = manage_figure.create_figure(
            panel_aspect_ratio=1.0,
            figure_layout=style_figure.FigureLayout(
                figure_width=paper_style.column_width(fraction=1.0),
            ),
        )
        plot_frame(
            panel=panel,
            array_2d=array_2d,
            value_range=vortex_run.value_range,
            num_crossings=sim_time / crossing_time,
            vortex_mach=vortex_mach,
        )
        manage_figure.save_figure(
            figure=figure,
            figure_path=frames_dir / f"frame_{_frame_index:04d}.png",
            verbose=False,
        )
    manage_figure.animate_frames_to_video(
        frames_dir=frames_dir,
        video_path=FIGURE_DIR / f"{vortex_run.movie_name}.mp4",
        frames_per_second=FRAMES_PER_SECOND,
    )


##
## === PROGRAM MAIN
##


def main() -> None:
    paper_style.setup_plotting_script()
    for _vortex_run in VORTEX_RUNS:
        animate_run(vortex_run=_vortex_run)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    raise SystemExit(
        main(),
    )

## } SCRIPT
