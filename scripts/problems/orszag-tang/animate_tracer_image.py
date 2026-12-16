## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from pathlib import Path

## third-party
import numpy

from matplotlib import image as mpl_image
from numpy import typing as numpy_typing
from scipy import spatial

## personal
from jormi.ww_io import manage_io
from jormi.ww_plots import (
    manage_figure,
    plot_data,
    style_figure,
)
from jormi.ww_types import bounds_types

## local
from local_helpers import paper_style

##
## === DATA STRUCTURES
##


@dataclass(frozen=True)
class TracerSnapshot:
    sim_time: float
    positions: numpy_typing.NDArray[numpy.floating]


##
## === CONSTANTS
##

## inputs and outputs
ROOT_DIR: Path = Path(__file__).parents[3]
EXTRACTED_DIR: Path = ROOT_DIR / "datasets/problems/orszag-tang/num_cells=512/q26-b25-ppm_ep-tracers/quokka-astro/commit=9ae88e97c/extracted"
FIGURE_DIR: Path = ROOT_DIR / "figures/problems/orszag-tang/num_cells=512"
IMAGE_NAME: str = "quokka-rocket-colour"
IMAGE_PATH: Path = ROOT_DIR / f"figures/problems/orszag-tang/images.gitignored/{IMAGE_NAME}.png"
MOVIE_PATH: Path = FIGURE_DIR / f"tracer-{IMAGE_NAME}.mp4"
FRAMES_DIR: Path = FIGURE_DIR / f"tracer-{IMAGE_NAME}-frames.gitignored"
NUM_PIXELS: int = 512

## plotting details
AXIS_BOUNDS: tuple[tuple[float, float], tuple[float, float]] = ((-0.5, 0.5), (-0.5, 0.5))
DOMAIN_WIDTH: float = 1.0
FRAMES_PER_SECOND: int = 24

##
## === HELPER FUNCTIONS
##


def load_tracer_series(
    *,
    extracted_dir: Path,
) -> list[TracerSnapshot]:
    """Load the tracer positions of every snapshot in `extracted_dir`, ordered by simulation time; rows follow the same tracers throughout."""
    snapshot_paths = sorted(extracted_dir.glob("tracer_positions-index=*.npz"))
    if not snapshot_paths:
        raise FileNotFoundError(f"no tracer positions found in: {extracted_dir}.")
    tracer_series = []
    first_keys = None
    for _snapshot_path in snapshot_paths:
        with numpy.load(_snapshot_path) as data:
            if (first_keys is None):
                first_keys = data["keys"]
            if not numpy.array_equal(data["keys"], first_keys):
                raise ValueError(f"tracer keys differ from the first snapshot in: {_snapshot_path}.")
            tracer_series.append(
                TracerSnapshot(
                    sim_time=float(data["sim_time"]),
                    positions=data["positions"].astype(numpy.float64),
                ),
            )
    return sorted(tracer_series, key=lambda _snapshot: _snapshot.sim_time)


def sample_image_colours(
    *,
    image_path: Path,
    positions: numpy_typing.NDArray[numpy.floating],
) -> numpy_typing.NDArray[numpy.floating]:
    """Red, green and blue (0 to 1) of the image at each position, with the central square of the image stretched over the domain and its top row at the top."""
    image = mpl_image.imread(image_path)[..., :3]
    num_rows, num_cols = image.shape[:2]
    square_width = min(num_rows, num_cols)
    row_offset = (num_rows - square_width) // 2
    col_offset = (num_cols - square_width) // 2
    domain_fractions = (positions - AXIS_BOUNDS[0][0]) / DOMAIN_WIDTH
    col_indices = col_offset + numpy.clip((domain_fractions[:, 0] * square_width).astype(int), 0, square_width - 1)
    row_indices = row_offset + numpy.clip(((1.0 - domain_fractions[:, 1]) * square_width).astype(int), 0, square_width - 1)
    return image[row_indices, col_indices].astype(numpy.float64)


def render_tracer_image(
    *,
    positions: numpy_typing.NDArray[numpy.floating],
    tracer_colours: numpy_typing.NDArray[numpy.floating],
) -> plot_data.RGBImage:
    """Image on a `NUM_PIXELS` square grid with each channel indexed [x, y], each pixel taking the colour of its nearest tracer across the periodic boundaries."""
    wrapped_positions = numpy.mod(positions - AXIS_BOUNDS[0][0], DOMAIN_WIDTH)
    tracer_tree = spatial.KDTree(wrapped_positions, boxsize=DOMAIN_WIDTH)
    pixel_centres = (numpy.arange(NUM_PIXELS) + 0.5) * DOMAIN_WIDTH / NUM_PIXELS
    pixel_x0, pixel_x1 = numpy.meshgrid(pixel_centres, pixel_centres, indexing="ij")
    _, nearest_rows = tracer_tree.query(numpy.column_stack([pixel_x0.ravel(), pixel_x1.ravel()]))
    pixel_colours = tracer_colours[nearest_rows]
    return plot_data.RGBImage(
        red=pixel_colours[:, 0].reshape(NUM_PIXELS, NUM_PIXELS),
        green=pixel_colours[:, 1].reshape(NUM_PIXELS, NUM_PIXELS),
        blue=pixel_colours[:, 2].reshape(NUM_PIXELS, NUM_PIXELS),
    )


##
## === PANEL FUNCTIONS
##


def plot_frame(
    *,
    panel: manage_figure.Panel,
    tracer_snapshot: TracerSnapshot,
    tracer_colours: numpy_typing.NDArray[numpy.floating],
) -> None:
    plot_data.plot_2d_rgb_image(
        panel=panel,
        rgb_image=render_tracer_image(
            positions=tracer_snapshot.positions,
            tracer_colours=tracer_colours,
        ),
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
    )
    panel.set_axis_off()


##
## === PROGRAM MAIN
##


def main() -> None:
    paper_style.setup_plotting_script()
    manage_io.create_directory(
        directory=FRAMES_DIR,
        verbose=False,
    )
    tracer_series = load_tracer_series(extracted_dir=EXTRACTED_DIR)
    tracer_colours = sample_image_colours(
        image_path=IMAGE_PATH,
        positions=tracer_series[0].positions,
    )
    for _frame_index, _tracer_snapshot in enumerate(tracer_series):
        figure, panel = manage_figure.create_figure(
            panel_aspect_ratio=1.0,
            figure_layout=style_figure.FigureLayout(
                figure_width=paper_style.column_width(fraction=1.0),
                figure_padding=style_figure.FigurePadding(
                    left_pt=0.0,
                    right_pt=0.0,
                    bottom_pt=0.0,
                    top_pt=0.0,
                ),
            ),
        )
        plot_frame(
            panel=panel,
            tracer_snapshot=_tracer_snapshot,
            tracer_colours=tracer_colours,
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
