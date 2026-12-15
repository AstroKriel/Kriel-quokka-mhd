## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
import argparse
from pathlib import Path

## third-party
import numpy

##
## === CONSTANTS
##

## the flow is 2D, so tracers stacked in x_2 move together; keep the layer whose cell centre is nearest this height
LAYER_HEIGHT: float = 0.0

##
## === HELPER FUNCTIONS
##


## copied from `measure_slab_run.py` in `kriel-decaying-mhd/threads/decay-experiments/scripts/`
def read_tracer_positions(
    *,
    snapshot_directory: Path,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    tracer_directory = snapshot_directory / "tracer_particles"
    header_lines = (tracer_directory / "Header").read_text().splitlines()
    num_real_components = int(header_lines[2])
    num_int_components = int(header_lines[3 + num_real_components])
    grid_count_line_index = 3 + num_real_components + 1 + num_int_components + 4
    num_grids = int(header_lines[grid_count_line_index])
    grid_lines = header_lines[grid_count_line_index + 1 : grid_count_line_index + 1 + num_grids]
    particle_keys = []
    particle_positions = []
    for _grid_line in grid_lines:
        file_number, num_particles, byte_offset = (int(_value) for _value in _grid_line.split())
        if num_particles == 0:
            continue
        with (tracer_directory / "Level_0" / f"DATA_{file_number:05d}").open("rb") as data_file:
            data_file.seek(byte_offset)
            int_data = numpy.fromfile(data_file, dtype=numpy.int32, count=num_particles * (2 + num_int_components))
            real_data = numpy.fromfile(data_file, dtype=numpy.float64, count=num_particles * (3 + num_real_components))
        int_table = int_data.reshape(num_particles, 2 + num_int_components)
        real_table = real_data.reshape(num_particles, 3 + num_real_components)
        particle_keys.append(int_table[:, 0].astype(numpy.int64) * 1_000_000 + int_table[:, 1])
        particle_positions.append(real_table[:, :3])
    keys = numpy.concatenate(particle_keys)
    positions = numpy.concatenate(particle_positions)
    sort_order = numpy.argsort(keys)
    return keys[sort_order], positions[sort_order]


def read_sim_time(
    *,
    snapshot_directory: Path,
) -> float:
    header_lines = (snapshot_directory / "Header").read_text().splitlines()
    num_fields = int(header_lines[1])
    return float(header_lines[2 + num_fields + 1])


def select_layer_keys(
    *,
    keys: numpy.ndarray,
    positions: numpy.ndarray,
) -> numpy.ndarray:
    """Keys of the tracers that start in the x_2 layer nearest `LAYER_HEIGHT`."""
    layer_heights = numpy.unique(numpy.round(positions[:, 2], decimals=6))
    chosen_height = layer_heights[numpy.argmin(numpy.abs(layer_heights - LAYER_HEIGHT))]
    is_in_layer = numpy.abs(positions[:, 2] - chosen_height) < 1e-6
    return keys[is_in_layer]


##
## === PROGRAM MAIN
##


def main() -> None:
    parser = argparse.ArgumentParser(description="Save the x_0 and x_1 positions of one x_2 layer of tracers at every snapshot.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    user_args = parser.parse_args()
    user_args.output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_directories = sorted(user_args.input_dir.glob("plt*"))
    layer_keys = None
    for _snapshot_directory in snapshot_directories:
        keys, positions = read_tracer_positions(snapshot_directory=_snapshot_directory)
        if (layer_keys is None):
            layer_keys = select_layer_keys(
                keys=keys,
                positions=positions,
            )
        layer_rows = numpy.searchsorted(keys, layer_keys)
        if not numpy.array_equal(keys[layer_rows], layer_keys):
            raise ValueError(f"tracers of the chosen layer are missing in: {_snapshot_directory}.")
        index = _snapshot_directory.name.removeprefix("plt")
        numpy.savez(
            user_args.output_dir / f"tracer_positions-index={index}.npz",
            sim_time=read_sim_time(snapshot_directory=_snapshot_directory),
            keys=layer_keys,
            positions=positions[layer_rows, :2].astype(numpy.float32),
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    raise SystemExit(
        main(),
    )

## } SCRIPT
