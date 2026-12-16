## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from pathlib import Path

## third-party
import numpy

from matplotlib import colors as mpl_colors
from matplotlib import figure as mpl_figure
from matplotlib import patches as mpl_patches
from matplotlib import ticker as mpl_ticker
from numpy import typing as numpy_typing

## personal
from jormi.ww_arrays import guard_nonfinite_values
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
from local_helpers import paper_style

##
## === DATA STRUCTURES
##


@dataclass(frozen=True)
class ZoomRegion:
    """
    A rectangular region spanning `x_lo` to `x_hi` and `y_lo` to `y_hi`, in domain units.

    Every bound lies inside `DOMAIN_BOUNDS`. A high bound below its low bound wraps across the periodic
    boundary: `x_lo=0.3, x_hi=-0.485` runs from 0.3 to the right edge, then on from the left edge to -0.485.
    """

    x_lo: float
    x_hi: float
    y_lo: float
    y_hi: float

    def __post_init__(
        self,
    ) -> None:
        for bound_name, bound_value, (domain_lo, domain_hi) in (
            ("x_lo", self.x_lo, DOMAIN_BOUNDS[0]),
            ("x_hi", self.x_hi, DOMAIN_BOUNDS[0]),
            ("y_lo", self.y_lo, DOMAIN_BOUNDS[1]),
            ("y_hi", self.y_hi, DOMAIN_BOUNDS[1]),
        ):
            if not (domain_lo <= bound_value <= domain_hi):
                raise ValueError(f"`{bound_name}` = {bound_value} lies outside the domain [{domain_lo}, {domain_hi}].")
        if (self.x_lo == self.x_hi) or (self.y_lo == self.y_hi):
            raise ValueError("a zoom region needs a nonzero extent along both axes.")

    @property
    def x_extent(
        self,
    ) -> float:
        return compute_wrapped_extent(
            bound_lo=self.x_lo,
            bound_hi=self.x_hi,
            domain_range=DOMAIN_BOUNDS[0],
        )

    @property
    def y_extent(
        self,
    ) -> float:
        return compute_wrapped_extent(
            bound_lo=self.y_lo,
            bound_hi=self.y_hi,
            domain_range=DOMAIN_BOUNDS[1],
        )

    @property
    def unwrapped_array_axes(
        self,
    ) -> plot_data.ArrayAxes:
        """Bounds that run on past the domain edge, rather than wrapping, so a zoom plots as one continuous patch."""
        return plot_data.ArrayAxes(
            data_format="xy",
            axis0_bounds=bounds_types.StrictlyIncreasingBounds(
                lower=self.x_lo,
                upper=self.x_lo + self.x_extent,
            ),
            axis1_bounds=bounds_types.StrictlyIncreasingBounds(
                lower=self.y_lo,
                upper=self.y_lo + self.y_extent,
            ),
        )

    @property
    def aspect_ratio(
        self,
    ) -> float:
        return self.x_extent / self.y_extent


##
## === CONSTANTS
##

## inputs and outputs
ROOT_DIR: Path = Path(__file__).parents[3]
EXTRACTED_DIR: Path = ROOT_DIR / "datasets/problems/orszag-tang/num_cells=8192/q26-b25-ppm_ep/extracted"
SLICE_GLOB: str = "current_density-comp=x_2-slice=x_2-index=*-amr_level=0.npz"
TARGET_TIME: float = 0.85
FIGURE_DIR: Path = ROOT_DIR / "figures/problems/orszag-tang/num_cells=8192"
FIGURE_NAME: str = "current-density"

## plotting details
PALETTE_NAME: str = "cmr.ocean"
COLORBAR_PERCENTILES: tuple[float, float] = (1.0, 99.9)
RULER_TICK_STEP: float = 0.05
RULER_LABEL_STEP: float = 0.25
DOMAIN_BOUNDS: tuple[tuple[float, float], tuple[float, float]] = ((-0.5, 0.5), (-0.5, 0.5))
FULL_REGION: ZoomRegion = ZoomRegion(
    x_lo=DOMAIN_BOUNDS[0][0],
    x_hi=DOMAIN_BOUNDS[0][1],
    y_lo=DOMAIN_BOUNDS[1][0],
    y_hi=DOMAIN_BOUNDS[1][1],
)
## numbered from 1 in output names
ZOOM_REGIONS: tuple[ZoomRegion, ...] = (
    ZoomRegion(
        x_lo=-0.30,
        x_hi=0.05,
        y_lo=-0.0275,
        y_hi=0.15,
    ),
    ZoomRegion(
        x_lo=0.30,
        x_hi=-0.485,
        y_lo=-0.20,
        y_hi=0.025,
    ),
    ZoomRegion(
        x_lo=-0.30,
        x_hi=-0.125,
        y_lo=0.235,
        y_hi=0.425,
    ),
)

##
## === HELPER FUNCTIONS
##


def load_log10_field(
    *,
    slice_path: Path,
) -> numpy_typing.NDArray[numpy.floating]:
    """Load the slice in `slice_path` as log10 of its amplitude."""
    with numpy.load(slice_path) as data:
        print(f"sim_time = {float(data['sim_time']):.4f}")
        return guard_nonfinite_values.compute_safe_log10(numpy.abs(data["sarray_2d"]))


def compute_wrapped_extent(
    *,
    bound_lo: float,
    bound_hi: float,
    domain_range: tuple[float, float],
) -> float:
    """Length from `bound_lo` to `bound_hi`, wrapping across the periodic boundary when `bound_hi` < `bound_lo`."""
    if bound_hi > bound_lo:
        return bound_hi - bound_lo
    return bound_hi - bound_lo + (domain_range[1] - domain_range[0])


def split_at_domain_edge(
    *,
    bound_lo: float,
    bound_hi: float,
    domain_range: tuple[float, float],
) -> list[tuple[float, float]]:
    """The pieces of `bound_lo` to `bound_hi` that lie inside `domain_range`; two when the span wraps."""
    if bound_hi > bound_lo:
        return [(bound_lo, bound_hi)]
    return [(bound_lo, domain_range[1]), (domain_range[0], bound_hi)]


## adapted from `plot_structure_zoomins.py` (`crop_to_region`), on a bare array over `DOMAIN_BOUNDS`, wrapping periodically
def crop_to_region(
    *,
    sarray_2d: numpy_typing.NDArray[numpy.floating],
    zoom_region: ZoomRegion,
) -> numpy_typing.NDArray[numpy.floating]:
    num_cells_x, num_cells_y = sarray_2d.shape
    (domain_x_lo, domain_x_hi), (domain_y_lo, domain_y_hi) = DOMAIN_BOUNDS
    index_x_start = round((zoom_region.x_lo - domain_x_lo) / (domain_x_hi - domain_x_lo) * num_cells_x)
    index_y_start = round((zoom_region.y_lo - domain_y_lo) / (domain_y_hi - domain_y_lo) * num_cells_y)
    num_region_cells_x = round(zoom_region.x_extent / (domain_x_hi - domain_x_lo) * num_cells_x)
    num_region_cells_y = round(zoom_region.y_extent / (domain_y_hi - domain_y_lo) * num_cells_y)
    x_cropped_sarray_2d = numpy.take(
        sarray_2d,
        numpy.arange(index_x_start, index_x_start + num_region_cells_x),
        axis=0,
        mode="wrap",
    )
    return numpy.take(
        x_cropped_sarray_2d,
        numpy.arange(index_y_start, index_y_start + num_region_cells_y),
        axis=1,
        mode="wrap",
    )


def create_borderless_figure(
    *,
    zoom_region: ZoomRegion,
) -> tuple[mpl_figure.Figure, manage_figure.Panel]:
    return manage_figure.create_figure(
        panel_aspect_ratio=zoom_region.aspect_ratio,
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


##
## === PANEL FUNCTIONS
##


def plot_region(
    *,
    panel: manage_figure.Panel,
    sarray_2d: numpy_typing.NDArray[numpy.floating],
    zoom_region: ZoomRegion,
    colorbar_bounds: bounds_types.IncreasingBounds,
) -> None:
    plot_data.plot_2d_array(
        panel=panel,
        array_2d=numpy.clip(
            crop_to_region(
                sarray_2d=sarray_2d,
                zoom_region=zoom_region,
            ),
            colorbar_bounds.lower,
            colorbar_bounds.upper,
        ),
        array_axes=zoom_region.unwrapped_array_axes,
        colorbar_bounds=colorbar_bounds,
        palette_config=add_color.SequentialPaletteConfig(palette_name=PALETTE_NAME),
        add_colorbar=False,
    )


def add_domain_rulers(
    *,
    panel: manage_figure.Panel,
) -> None:
    """Tick both axes every `RULER_TICK_STEP` and label every `RULER_LABEL_STEP`, in the domain units `ZOOM_REGIONS` uses."""
    for axis in (panel.xaxis, panel.yaxis):
        axis.set_major_locator(mpl_ticker.MultipleLocator(RULER_LABEL_STEP))
        axis.set_minor_locator(mpl_ticker.MultipleLocator(RULER_TICK_STEP))
    panel.set_xlabel(r"$x_0$")
    panel.set_ylabel(r"$x_1$")


## adapted from `plot_structure_zoomins.py` (`overlay_zoomin_box`): one box per piece of a wrapped region, labelled on the largest
def overlay_zoomin_box(
    *,
    panel: manage_figure.Panel,
    zoom_region: ZoomRegion,
    region_label: str,
) -> None:
    figure_params = style_figure.get_figure_params()
    frame_params = figure_params.frame_params
    x_pieces = split_at_domain_edge(
        bound_lo=zoom_region.x_lo,
        bound_hi=zoom_region.x_hi,
        domain_range=DOMAIN_BOUNDS[0],
    )
    y_pieces = split_at_domain_edge(
        bound_lo=zoom_region.y_lo,
        bound_hi=zoom_region.y_hi,
        domain_range=DOMAIN_BOUNDS[1],
    )
    box_pieces = [(_x_piece, _y_piece) for _x_piece in x_pieces for _y_piece in y_pieces]
    for (_x_lo, _x_hi), (_y_lo, _y_hi) in box_pieces:
        panel.add_patch(
            mpl_patches.Rectangle(
                (_x_lo, _y_lo),
                _x_hi - _x_lo,
                _y_hi - _y_lo,
                facecolor=mpl_colors.to_rgba("white", alpha=0.15),
                edgecolor="white",
                linewidth=frame_params.line_width_pt,
                zorder=3,
            ),
        )
    largest_piece = max(
        box_pieces,
        key=lambda _box_piece: (_box_piece[0][1] - _box_piece[0][0]) * (_box_piece[1][1] - _box_piece[1][0]),
    )
    add_region_label(
        panel=panel,
        box_piece=largest_piece,
        region_label=region_label,
        text_size_pt=figure_params.text_size_params.axis_label_size_pt,
    )


def add_region_label(
    *,
    panel: manage_figure.Panel,
    box_piece: tuple[tuple[float, float], tuple[float, float]],
    region_label: str,
    text_size_pt: float,
) -> None:
    """Label `box_piece` above its centre, pulled in line with any side that sits on the domain edge so the label stays inside."""
    (x_lo, x_hi), (y_lo, y_hi) = box_piece
    (domain_x_lo, domain_x_hi), (domain_y_lo, domain_y_hi) = DOMAIN_BOUNDS
    if x_hi >= domain_x_hi:
        x_position = x_hi
        x_alignment = box_positions.Positions.Side.Right
    elif x_lo <= domain_x_lo:
        x_position = x_lo
        x_alignment = box_positions.Positions.Side.Left
    else:
        x_position = 0.5 * (x_lo + x_hi)
        x_alignment = box_positions.Positions.Center.Center
    if y_hi >= domain_y_hi:
        y_position = y_lo
        y_alignment = box_positions.Positions.Side.Top
    else:
        y_position = y_hi
        y_alignment = box_positions.Positions.Side.Bottom
    annotate_panel.add_text(
        panel=panel,
        x_pos_fraction=(x_position - domain_x_lo) / (domain_x_hi - domain_x_lo),
        y_pos_fraction=(y_position - domain_y_lo) / (domain_y_hi - domain_y_lo),
        label=region_label,
        x_alignment=x_alignment,
        y_alignment=y_alignment,
        text_color="white",
        text_size_pt=text_size_pt,
    )


##
## === PROGRAM MAIN
##


def main() -> None:
    paper_style.setup_plotting_script()
    slice_path = find_snapshots.find_npz_near_time(
        extracted_dir=EXTRACTED_DIR,
        glob_pattern=SLICE_GLOB,
        target_time=TARGET_TIME,
    )
    log10_field = load_log10_field(slice_path=slice_path)
    colorbar_percentiles = numpy.nanpercentile(log10_field, COLORBAR_PERCENTILES)
    colorbar_bounds = bounds_types.IncreasingBounds(
        lower=float(colorbar_percentiles[0]),
        upper=float(colorbar_percentiles[1]),
    )
    labeled_zoom_regions = [
        (f"region-{_region_number}", _zoom_region) for _region_number, _zoom_region in enumerate(ZOOM_REGIONS, start=1)
    ]
    for _region_label, _zoom_region in [("full", FULL_REGION), *labeled_zoom_regions]:
        figure, panel = create_borderless_figure(zoom_region=_zoom_region)
        plot_region(
            panel=panel,
            sarray_2d=log10_field,
            zoom_region=_zoom_region,
            colorbar_bounds=colorbar_bounds,
        )
        panel.set_axis_off()
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=FIGURE_DIR / f"{FIGURE_NAME}-zoomin={_region_label}.png",
        )
    figure, panel = manage_figure.create_figure(
        panel_aspect_ratio=1.0,
        figure_layout=style_figure.FigureLayout(
            figure_width=paper_style.column_width(fraction=1.0),
        ),
    )
    plot_region(
        panel=panel,
        sarray_2d=log10_field,
        zoom_region=FULL_REGION,
        colorbar_bounds=colorbar_bounds,
    )
    for _region_label, _zoom_region in labeled_zoom_regions:
        overlay_zoomin_box(
            panel=panel,
            zoom_region=_zoom_region,
            region_label=_region_label,
        )
    add_domain_rulers(panel=panel)
    manage_figure.save_and_close_figure(
        figure=figure,
        figure_path=FIGURE_DIR / f"{FIGURE_NAME}-zoomins-index.png",
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    raise SystemExit(
        main(),
    )

## } SCRIPT
