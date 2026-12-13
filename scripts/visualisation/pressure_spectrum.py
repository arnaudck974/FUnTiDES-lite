#!/usr/bin/env python3
"""Compute a radial spatial spectrum from pressure-only SEM snapshots.

Example, from a simulation directory:
  python3 /path/to/FUnTiDES-lite/scripts/visualisation/pressure_spectrum.py snapshots \
      --steps 600 900 1200 --dt 0.0005 --window hann \
      --output figures/pressure_spectrum.png

Protocol:
* Require a complete, uniformly spaced Cartesian grid, with x varying fastest.
  Coordinate uniformity allows 8*float32_epsilon*coordinate_scale for rounding;
  both this bound and the measured residual are recorded. No interpolation.
* Subtract the pressure mean. With Hann, multiply by three symmetric 1D Hann
  windows and subtract the resulting mean again. No window-amplitude correction.
* Use forward-normalized rfftn, restoring missing conjugate modes by weighting.
* Sum squared coefficients in radial shells, then divide by shell width.
  Frequencies are in cycles/m, not Hz. The integral equals the mean square of
  the processed field, not kinetic energy or, with Hann, the original variance.
* Shells are centered on multiples of the smallest Cartesian frequency increment.
  The DC shell is retained in JSON and omitted on the logarithmic plot. All
  represented modes, including corners of the Fourier cube, enter Parseval.

Without a window, the DFT periodically extends the samples. It uses periods
nx*dx, ny*dy, nz*dz, including the interval between the last and first samples;
these need not equal the coordinate spans (nx-1)*dx, etc. Hann reduces boundary
discontinuities but changes spatial weighting and can affect time comparisons.
The radial reduction combines directions; it does not establish isotropy.

Only the requested figure and its same-stem JSON are written. No solver,
snapshot, benchmark metric or simulation setting is changed.
"""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.snapshot_io import load_mesh, load_snapshot


def inspect_grid(path):
    """Verify coordinates before interpreting the flat pressure array as z,y,x."""
    coordinates = load_mesh(path)
    axes = [np.unique(coordinates[:, axis]) for axis in range(3)]
    nx, ny, nz = map(len, axes)
    if min(nx, ny, nz) < 2 or nx * ny * nz != len(coordinates):
        raise ValueError("Le maillage doit être une grille cartésienne 3D complète")
    grid = coordinates.reshape(nz, ny, nx, 3)
    expected = (axes[0][None, None, :], axes[1][None, :, None], axes[2][:, None, None])
    for axis in range(3):
        if not np.array_equal(grid[..., axis], np.broadcast_to(expected[axis], (nz, ny, nx))):
            raise ValueError("Ordre des nœuds incorrect : x doit varier le plus vite, puis y et z")

    spacing, residuals, bounds = [], [], []
    for axis, values in zip("xyz", axes):
        values = values.astype(np.float64)
        delta = float((values[-1] - values[0]) / (len(values) - 1))
        ideal = values[0] + np.arange(len(values)) * delta
        residual = float(np.max(np.abs(values - ideal)))
        scale = max(abs(float(values[0])), abs(float(values[-1])), delta)
        bound = 8 * np.finfo(np.float32).eps * scale
        if delta <= 0 or residual > bound:
            raise ValueError(f"Axe {axis} non uniforme : écart {residual:g}, "
                             f"borne d'arrondi float32 {bound:g}. Aucune interpolation effectuée")
        spacing.append(delta)
        residuals.append(residual)
        bounds.append(float(bound))
    return {
        "shape_zyx": [nz, ny, nx],
        "spacing_xyz_m": spacing,
        "coordinate_span_xyz_m": [float(a[-1]) - float(a[0]) for a in axes],
        "dft_period_xyz_m": [n * d for n, d in zip((nx, ny, nz), spacing)],
        "uniformity_max_residual_xyz_m": residuals,
        "coordinate_roundoff_bound_xyz_m": bounds,
    }


def compute_spectrum(pressures, shape_zyx, spacing_xyz, window):
    """Return radial bins and the normalized spectrum of one real 3D field."""
    if window not in ("none", "hann"):
        raise ValueError("La fenêtre doit être 'none' ou 'hann'")
    nz, ny, nx = shape_zyx
    dx, dy, dz = spacing_xyz
    if min(nx, ny, nz) < 2 or not all(math.isfinite(d) and d > 0 for d in spacing_xyz):
        raise ValueError("Dimensions et espacements du maillage invalides")
    field = np.array(pressures, dtype=np.float64, copy=True).reshape(nz, ny, nx)
    if not np.all(np.isfinite(field)):
        raise ValueError("Pressions non finies")

    # Measure boundary mismatch without imposing a physical acceptance threshold.
    mismatch = max(float(np.max(np.abs(np.take(field, 0, axis=axis) -
                                       np.take(field, -1, axis=axis)))) for axis in range(3))
    mean = float(field.mean())
    field -= mean
    original_variance = float(np.mean(field * field))
    window_mean = 0.0
    if window == "hann":
        if min(nx, ny, nz) < 3:
            raise ValueError("Hann nécessite au moins trois nœuds par direction")
        # Separable window: do not allocate a second full 3D window array.
        for axis, length in enumerate(field.shape):
            broadcast_shape = [1, 1, 1]
            broadcast_shape[axis] = length
            field *= np.hanning(length).reshape(broadcast_shape)
        window_mean = float(field.mean())
        field -= window_mean
    real_power = float(np.mean(field * field))
    coefficients = np.fft.rfftn(field, norm="forward")
    del field

    qx = np.fft.rfftfreq(nx, d=dx)
    qy = np.fft.fftfreq(ny, d=dy)
    qz = np.fft.fftfreq(nz, d=dz)
    dq = min(1 / (nx * dx), 1 / (ny * dy), 1 / (nz * dz))
    maxima = [float(np.max(np.abs(q))) for q in (qx, qy, qz)]
    maximum_q = math.sqrt(sum(q * q for q in maxima))
    shell_count = math.floor(maximum_q / dq + 0.5) + 1
    centers = np.arange(shell_count, dtype=np.float64) * dq
    # Half-width DC shell; subsequent shells have width dq. Frequencies >= dq
    # cannot fall into the DC shell because of rounding at an integer boundary.
    edges = np.r_[0.0, (np.arange(shell_count, dtype=np.float64) + 0.5) * dq]
    widths = np.diff(edges)

    multiplicity = np.full(len(qx), 2, dtype=np.int64)
    multiplicity[0] = 1
    if nx % 2 == 0:
        multiplicity[-1] = 1  # The Nyquist plane is not duplicated.
    mode_weights = np.broadcast_to(multiplicity, (ny, len(qx)))
    xy_q_squared = qy[:, None] ** 2 + qx[None, :] ** 2
    shell_power = np.zeros(shell_count, dtype=np.float64)
    mode_counts = np.zeros(shell_count, dtype=np.int64)
    fourier_power = 0.0
    # Process one Fourier plane at a time instead of storing 3D frequency grids.
    for index, q in enumerate(qz):
        radius = np.sqrt(xy_q_squared + q * q)
        plane = coefficients[index]
        power = (plane.real ** 2 + plane.imag ** 2) * multiplicity
        fourier_power += float(power.sum())
        shell_power += np.histogram(radius, bins=edges, weights=power)[0]
        mode_counts += np.histogram(radius, bins=edges, weights=mode_weights)[0]
    if int(mode_counts.sum()) != nx * ny * nz:
        raise ValueError("Le regroupement radial ne couvre pas tous les modes de Fourier")

    error = abs(fourier_power - real_power)
    return {
        "frequency_centers_cycles_per_m": centers.tolist(),
        "frequency_edges_cycles_per_m": edges.tolist(),
        "mode_counts": mode_counts.tolist(),
        "full_angular_coverage_limit_cycles_per_m": min(maxima),
    }, {
        "pressure_mean_removed": mean,
        "original_pressure_variance": original_variance,
        "mean_removed_after_window": window_mean,
        "opposite_face_maximum_difference": mismatch,
        "processed_field_mean_square": real_power,
        "fourier_mean_square": fourier_power,
        "parseval_absolute_error": error,
        "parseval_relative_error": error / real_power if real_power else 0.0,
        "radial_mean_square": float(shell_power.sum()),
        "power_per_shell": shell_power.tolist(),
        "radial_power_density": (shell_power / widths).tolist(),
    }


def analyze_spectra(directory, steps, dt, window):
    directory = Path(directory)
    steps = list(steps)
    if not steps or any(step < 0 for step in steps) or steps != sorted(set(steps)):
        raise ValueError("Les indices doivent être distincts, croissants et positifs ou nuls")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("Le pas de temps doit être fini et strictement positif")
    times = [(step + 1) * dt for step in steps]
    if not all(math.isfinite(time) for time in times):
        raise ValueError("Les temps physiques doivent être finis")
    grid = inspect_grid(directory / "mesh.bin")
    node_count = math.prod(grid["shape_zyx"])
    snapshots = []
    radial_bins = None
    for step, time in zip(steps, times):
        pressures = load_snapshot(directory / f"snapshot_{step}.bin", node_count)
        radial_bins, spectrum = compute_spectrum(
            pressures, grid["shape_zyx"], grid["spacing_xyz_m"], window,
        )
        del pressures
        snapshots.append({"timestep_index": step, "time_seconds": time, **spectrum})
        print(f"Indice {step} : puissance espace = {spectrum['processed_field_mean_square']:.9g}, "
              f"Fourier = {spectrum['fourier_mean_square']:.9g}, "
              f"écart relatif Parseval = {spectrum['parseval_relative_error']:.3g}, "
              f"somme des couronnes = {spectrum['radial_mean_square']:.9g}")
    return {
        "quantity": "radial_pressure_fluctuation_power_density",
        "frequency_unit": "cycles/m",
        "density_unit": "model_pressure_squared * m",
        "fft_normalization": "forward",
        "window": window,
        "window_amplitude_correction": False,
        "grid": grid,
        "radial_bins": radial_bins,
        "snapshots": snapshots,
    }


def plot_spectra(report, output, plt):
    bins = report["radial_bins"]
    frequencies = np.asarray(bins["frequency_centers_cycles_per_m"])[1:]
    coverage = bins["full_angular_coverage_limit_cycles_per_m"]
    fig, ax = plt.subplots(figsize=(11, 6))
    any_power = False
    try:
        for snapshot in report["snapshots"]:
            density = np.asarray(snapshot["radial_power_density"])[1:]
            any_power |= bool(np.any(density > 0))
            ax.plot(frequencies, np.where(density > 0, density, np.nan),
                    label=f"t = {snapshot['time_seconds']:.6g} s (indice {snapshot['timestep_index']})")
        ax.set_xscale("log")
        if any_power:
            ax.set_yscale("log")
        else:
            ax.text(0.5, 0.5, "Champs sans fluctuations : spectres nuls", transform=ax.transAxes,
                    ha="center")
            ax.set_ylim(0, 1)
        ax.axvspan(coverage, frequencies[-1], color="grey", alpha=0.15,
                   label="Couverture angulaire incomplète")
        ax.set(xlabel="Fréquence spatiale radiale q (cycles/m), longueur d'onde = 1/q",
               ylabel="Densité spectrale radiale (unités de pression² × m)",
               title=f"Spectre spatial de pression — fenêtre : {report['window']}")
        ax.grid(alpha=0.2, which="both")
        ax.legend()
        note = ("Hann modifie la pondération spatiale : les amplitudes incluent cet effet."
                if report["window"] == "hann" else "Sans fenêtre : prolongation périodique des échantillons.")
        fig.text(0.5, 0.02, note + "\nMoyenne retirée ; mode q=0 non tracé. "
                 "Les couronnes somment les puissances, sans moyenne par mode.", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.10, 1, 1))
        fig.savefig(output, dpi=200)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, help="Dossier contenant mesh.bin et les snapshots")
    parser.add_argument("--steps", nargs="+", type=int, required=True)
    parser.add_argument("--dt", type=float, required=True, help="Pas de temps réel en secondes")
    parser.add_argument("--window", choices=("none", "hann"), required=True,
                        help="none : prolongation périodique ; hann : atténuation des bords")
    parser.add_argument("--output", type=Path, default=Path("figures/pressure_spectrum.png"))
    args = parser.parse_args()
    if args.output.suffix.lower() not in (".png", ".svg", ".pdf"):
        parser.error("--output doit finir par .png, .svg ou .pdf")
    json_path = args.output.with_suffix(".json")
    if json_path.name == "metrics.json":
        parser.error("Choisir un autre nom de sortie pour conserver metrics.json")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        report = analyze_spectra(args.directory, args.steps, args.dt, args.window)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        plot_spectra(report, args.output, plt)
        json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Figure : {args.output}")
        print(f"Données : {json_path}")
    except (ImportError, OSError, ValueError, TypeError, OverflowError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
