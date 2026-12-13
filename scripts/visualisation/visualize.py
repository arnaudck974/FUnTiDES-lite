#!/usr/bin/env python3
"""Plot SEM proxy sismograms, snapshot slices and peak pressure maps."""

import argparse
from filecmp import cmp
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.analyze import load_metrics
from scripts.snapshot_io import load_mesh, load_snapshot


def load_pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save_metrics(section, values):
    # Simulation et visualisations partagent le rapport du dossier courant.
    path = Path("metrics.json")
    metrics = load_metrics()
    metrics["ad_hoc"]["visualization"][section] = values
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def plot_sismos(bin_path, output):
    plt = load_pyplot()
    start_read = perf_counter()
    # Native format: int32 receiver/sample counts, then float32 time + pressures.
    with bin_path.open("rb") as source:
        dimensions = np.fromfile(source, dtype="=i4", count=2)
        if dimensions.size != 2 or np.any(dimensions <= 0):
            raise ValueError("Expected positive receiver and sample counts")
        receivers, samples = map(int, dimensions)
        if bin_path.stat().st_size != 8 + 4 * samples * (receivers + 1):
            raise ValueError("Sismogram file size does not match its dimensions")
        values = np.fromfile(source, dtype="=f4")
    read_seconds = perf_counter() - start_read

    start_analysis = perf_counter()
    values = values.reshape(samples, receivers + 1)
    times = values[:, 0]
    pressures = values[:, 1:]
    preparation_seconds = perf_counter() - start_analysis

    start_visualization = perf_counter()
    fig, ax = plt.subplots()
    for receiver in range(receivers):
        ax.plot(times, pressures[:, receiver], label=f"receiver_{receiver}")
    ax.set(xlabel="Temps (s)", ylabel="Pression", title="Sismogrammes")
    ax.grid(True)
    ax.legend()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    render_seconds = perf_counter() - start_visualization
    save_metrics("sismograms", {
        "read_seconds": read_seconds,
        "preparation_seconds": preparation_seconds,
        "render_seconds": render_seconds,
    })
    print(output)


def edges(centers):
    midpoints = (centers[:-1] + centers[1:]) / 2
    return np.r_[centers[0], midpoints, centers[-1]]


def horizontal_plane(coordinates, requested_z):
    levels = np.unique(coordinates[:, 2])
    middle_z = (levels[0] + levels[-1]) / 2
    z = levels[np.argmin(abs(levels - (requested_z if requested_z is not None else middle_z)))]
    selected = coordinates[:, 2] == z
    x, x_index = np.unique(coordinates[selected, 0], return_inverse=True)
    y, y_index = np.unique(coordinates[selected, 1], return_inverse=True)
    if len(x) < 2 or len(y) < 2:
        raise ValueError(f"At least two x and y coordinates are needed at z={z:g}")
    return z, selected, x, y, x_index, y_index


def plane_grid(data, selected, x, y, x_index, y_index):
    pressure = np.full((len(y), len(x)), np.nan)
    pressure[y_index, x_index] = data[selected]
    return pressure


def plot_snapshots(paths, requested_z, out_dir):
    plt = load_pyplot()
    start_read = perf_counter()
    coordinates = load_mesh(paths[0].parent / "mesh.bin")
    node_count = len(coordinates)
    first = load_snapshot(paths[0], node_count)
    read_seconds = perf_counter() - start_read
    start_analysis = perf_counter()
    z, selected, x, y, x_index, y_index = horizontal_plane(coordinates, requested_z)

    planes = []
    preparation_seconds = perf_counter() - start_analysis
    for index, path in enumerate(paths):
        if index == 0:
            data = first
        else:
            start_read = perf_counter()
            data = load_snapshot(path, node_count)
            read_seconds += perf_counter() - start_read
        start_analysis = perf_counter()
        pressure = plane_grid(data, selected, x, y, x_index, y_index)
        planes.append((path, x, y, pressure))
        preparation_seconds += perf_counter() - start_analysis

    start_analysis = perf_counter()
    scale = max(np.nanmax(np.abs(pressure)) for _, _, _, pressure in planes)
    if scale == 0:
        scale = 1
    preparation_seconds += perf_counter() - start_analysis
    out_dir.mkdir(parents=True, exist_ok=True)
    render_seconds = 0.0
    for path, x, y, pressure in planes:
        start_visualization = perf_counter()
        fig, ax = plt.subplots()
        image = ax.pcolormesh(edges(x), edges(y), pressure,
                              cmap="RdBu_r", vmin=-scale, vmax=scale)
        ax.set(xlabel="x", ylabel="y", title=f"{path.name} — z = {z:g}")
        ax.set_aspect("equal")
        fig.colorbar(image, ax=ax, label="Pression")
        output = out_dir / f"{path.stem}.svg"
        fig.savefig(output, bbox_inches="tight")
        plt.close(fig)
        render_seconds += perf_counter() - start_visualization
        print(output)
    save_metrics("snapshots", {
        "read_seconds": read_seconds,
        "preparation_seconds": preparation_seconds,
        "render_seconds": render_seconds,
    })


def snapshot_files(directory):
    if not directory.is_dir():
        raise ValueError(f"Snapshot directory does not exist: {directory}")
    paths = []
    for path in directory.glob("snapshot_*.bin"):
        step = path.stem[len("snapshot_"):]
        if step.isdecimal() and path.is_file():
            paths.append((int(step), path))
    if not paths:
        raise ValueError(f"No snapshot_<step>.bin files found in {directory}")
    return sorted(paths)


def peak_from_snapshots(directory, mesh_path, node_count, interval):
    if not cmp(directory / "mesh.bin", mesh_path, shallow=False):
        raise ValueError("The peak and snapshot meshes must have identical coordinates and node order")

    files = snapshot_files(directory)
    selected = [(step, path) for step, path in files if step % interval == 0]
    expected_steps = range(0, files[-1][0] + 1, interval)
    steps = [step for step, _ in selected]
    if steps != list(expected_steps):
        raise ValueError(f"Expected one snapshot at each multiple of {interval} from step 0 "
                         f"through step {expected_steps[-1]} in {directory}")

    peak = np.zeros(node_count, dtype=np.float32)
    for _, path in selected:
        pressure = load_snapshot(path, node_count)
        np.abs(pressure, out=pressure)
        np.maximum(peak, pressure, out=peak)
    return peak, steps


def plot_peak(directory, snapshots, interval, requested_z, out_dir):
    mesh_path = directory / "mesh.bin"
    coordinates = load_mesh(mesh_path)
    node_count = len(coordinates)
    peak = load_snapshot(directory / "peak_pressure.bin", node_count)
    if np.any(peak < 0):
        raise ValueError("Peak pressure values must be nonnegative")
    sampled, steps = peak_from_snapshots(snapshots, mesh_path, node_count, interval)

    difference = peak - sampled
    print(f"Snapshots utilisés : {len(steps)} (pas {steps[0]} à {steps[-1]}, k={interval})")
    print(f"Écart absolu maximal sur le champ 3D : {np.abs(difference).max():.6g}")
    print(f"Nœuds où l’ad hoc sous-estime le pic : {np.count_nonzero(difference > 0)}/{node_count}")
    overestimated = np.count_nonzero(difference < 0)
    if overestimated:
        print(f"Nœuds où le pic ad hoc dépasse le pic in situ : {overestimated}/{node_count}. "
              "Vérifier que les simulations ont les mêmes paramètres.")

    z, selected, x, y, x_index, y_index = horizontal_plane(coordinates, requested_z)
    grid_args = (selected, x, y, x_index, y_index)
    in_situ_plane = plane_grid(peak, *grid_args)
    ad_hoc_plane = plane_grid(sampled, *grid_args)
    difference_plane = plane_grid(difference, *grid_args)
    amplitude_scale = max(np.nanmax(in_situ_plane), np.nanmax(ad_hoc_plane)) or 1
    difference_scale = np.nanmax(np.abs(difference_plane))
    x_edges, y_edges = edges(x), edges(y)

    plt = load_pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for ax, values, title in zip(axes[:2], (in_situ_plane, ad_hoc_plane),
                                 ("In situ · tous les pas", f"Ad hoc · k = {interval}")):
        amplitude_image = ax.pcolormesh(x_edges, y_edges, values, cmap="magma",
                                        vmin=0, vmax=amplitude_scale, rasterized=True)
        ax.set_title(title)
    fig.colorbar(amplitude_image, ax=axes[:2], label="Amplitude maximale de pression")

    if difference_scale:
        difference_image = axes[2].pcolormesh(x_edges, y_edges, difference_plane,
                                            cmap="RdBu_r", vmin=-difference_scale,
                                            vmax=difference_scale, rasterized=True)
        fig.colorbar(difference_image, ax=axes[2], label="Écart de pression")
    else:
        axes[2].set(xlim=(x_edges[0], x_edges[-1]), ylim=(y_edges[0], y_edges[-1]))
        axes[2].text(0.5, 0.5, "Écart nul sur cette coupe", ha="center",
                     transform=axes[2].transAxes)
    axes[2].set_title("In situ − ad hoc")

    for ax in axes:
        ax.set(xlabel="x", ylabel="y", aspect="equal")
    fig.suptitle(f"Carte d’amplitude maximale · coupe z = {z:g}")
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"peak_pressure_k{interval}.svg"
    fig.savefig(output)
    plt.close(fig)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sismos = commands.add_parser("sismos")
    sismos.add_argument("bin", type=Path)
    sismos.add_argument("--output", type=Path, default=Path("sismos.svg"))
    snapshots = commands.add_parser("snapshots")
    snapshots.add_argument(
        "directory", type=Path, help="directory containing snapshot_<step>.bin files"
    )
    snapshots.add_argument("--z", type=float, help="nearest available z plane")
    snapshots.add_argument("--out-dir", type=Path, default=Path("figures"))
    peak = commands.add_parser("peak", help="compare peak pressure maps")
    peak.add_argument("directory", type=Path, help="directory containing peak_pressure.bin and mesh.bin")
    peak.add_argument("--snapshots", type=Path, required=True,
                      help="raw snapshots from a simulation with the same parameters")
    peak.add_argument("--interval", type=int, default=1, help="compare using steps 0, k, 2k, …")
    peak.add_argument("--z", type=float, help="nearest available z plane")
    peak.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    if args.command == "sismos":
        plot_sismos(args.bin, args.output)
    else:
        try:
            if args.command == "snapshots":
                plot_snapshots([path for _, path in snapshot_files(args.directory)],
                               args.z, args.out_dir)
            else:
                if args.interval <= 0:
                    parser.error("--interval must be positive")
                plot_peak(args.directory, args.snapshots, args.interval, args.z, args.out_dir)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
