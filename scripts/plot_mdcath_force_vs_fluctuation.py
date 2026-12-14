#!/usr/bin/env python3
"""Plot force against motion metrics for C-alpha atoms in one mdCATH domain.

All valid frames from each selected replica are used; frames are not sampled.
By default, all C-alpha atoms in the domain are selected. Each invocation
writes one plot per graph type, with a separate panel for each replica:

1. ``|F_i(t)|`` against the atom's trajectory fluctuation
   ``sigma_i = std_t |x_i(t+1) - x_i(t)|``. Consecutive coordinates are
   Kabsch-aligned before displacements are calculated, and sigma is computed
   independently per replica. One point per C-alpha and replica pairs sigma
   with that atom's mean force magnitude over valid frames.
2. ``|F_i(t)|`` against coordinate-acceleration magnitude at valid three-frame
   centers. Previous and next frames are Kabsch-aligned to the center frame,
   then a centered second difference is calculated.

The force is the stored force magnitude, without mass division. Coordinate
acceleration is in A/ps^2; force is in kcal/mol/A. The acceleration graph uses
all valid C-alpha/frame observations and displays their density per replica.

Example:
    python scripts/plot_mdcath_force_vs_fluctuation.py --domain 1a02F00
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def _quarantine_file(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        return {}
    return payload.get("quarantine", payload)


def _decode_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "item"):
        value = value.item()
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
    return str(value)


def _atom_names_from_pdb(pdb_text: str) -> list[str]:
    return [
        line[12:16].strip()
        for line in pdb_text.splitlines()
        if line.startswith(("ATOM", "HETATM"))
    ]


def _frame_is_sane(coords, max_abs_coord: float, min_extent: float):
    import numpy as np

    finite = np.isfinite(coords).all(axis=(1, 2))
    safe = np.where(np.isfinite(coords), coords, 0.0)
    max_abs = np.abs(safe).max(axis=(1, 2))
    centered = safe - safe.mean(axis=1, keepdims=True)
    extent = np.linalg.norm(centered, axis=2).max(axis=1)
    return finite & (max_abs <= max_abs_coord) & (extent >= min_extent)


def _kabsch_align_to_reference(moving, reference):
    """Rigidly align an (N, 3) coordinate array onto a reference array."""
    import numpy as np

    moving = np.asarray(moving, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    moving_center = moving.mean(axis=0)
    reference_center = reference.mean(axis=0)
    moving_zero = moving - moving_center
    reference_zero = reference - reference_center
    covariance = moving_zero.T @ reference_zero
    u, _, vt = np.linalg.svd(covariance)
    correction = np.eye(3, dtype=np.float64)
    correction[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    return moving_zero @ rotation + reference_center


def _trajectory_fluctuation(
    coords_ds,
    quarantined_frames: set[int],
    *,
    max_abs_coord: float,
    min_extent: float,
    chunk_size: int = 32,
):
    """Return per-atom population std of aligned adjacent-frame displacements."""
    import numpy as np

    n_frames, n_atoms, xyz = coords_ds.shape
    if xyz != 3:
        raise ValueError(f"expected coordinate shape [frames, atoms, 3], got {coords_ds.shape}")
    if n_frames < 2 or n_atoms < 3:
        raise ValueError(f"need at least 2 frames and 3 atoms, got {coords_ds.shape}")

    mean = np.zeros(n_atoms, dtype=np.float64)
    sum_squared_deviation = np.zeros(n_atoms, dtype=np.float64)
    n_pairs = 0
    previous = None
    valid_frame_indices: list[int] = []

    for start in range(0, n_frames, chunk_size):
        stop = min(start + chunk_size, n_frames)
        coords_chunk = np.asarray(coords_ds[start:stop], dtype=np.float64)
        sane_frames = _frame_is_sane(coords_chunk, max_abs_coord, min_extent)
        for offset, coords in enumerate(coords_chunk):
            frame_index = start + offset
            if frame_index in quarantined_frames or not sane_frames[offset]:
                previous = None
                continue
            valid_frame_indices.append(frame_index)
            if previous is not None:
                next_aligned = _kabsch_align_to_reference(coords, previous)
                displacement = np.linalg.norm(next_aligned - previous, axis=1)
                n_pairs += 1
                delta = displacement - mean
                mean += delta / n_pairs
                sum_squared_deviation += delta * (displacement - mean)
            previous = coords.copy()

    if n_pairs == 0:
        raise ValueError("no adjacent valid frame pairs remain after coordinate filtering")
    fluctuation = np.sqrt(sum_squared_deviation / n_pairs)
    return fluctuation, n_pairs, valid_frame_indices


def _valid_three_frame_centers(valid_frame_indices: list[int]) -> list[int]:
    valid = set(valid_frame_indices)
    return [frame for frame in valid_frame_indices
            if frame - 1 in valid and frame + 1 in valid]


def _pearson_r(x, y) -> float:
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if len(x) < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _plot_replica_panels(
    data_by_replica: dict[str, dict[str, list]],
    output_path: Path,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    graph_type: str,
    np,
    plt,
) -> dict[str, Any]:
    all_x: list[float] = []
    all_y: list[float] = []
    replica_r: dict[str, float] = {}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(data_by_replica.items(), key=lambda item: int(item[0]))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True,
                             constrained_layout=True)
    axes_flat = axes.ravel()
    mappable = None

    for ax, (replica, data) in zip(axes_flat, ordered):
        x = np.asarray(data["x"], dtype=np.float64)
        y = np.asarray(data["y"], dtype=np.float64)
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]
        ca_ordinals = np.asarray(data["ca_ordinal"], dtype=np.float64)[valid]
        if not len(x):
            ax.set_visible(False)
            continue
        r_value = _pearson_r(x, y)
        replica_r[replica] = r_value
        all_x.extend(x.tolist())
        all_y.extend(y.tolist())

        if graph_type == "fluctuation":
            mappable = ax.scatter(x, y, c=ca_ordinals, cmap="viridis", vmin=0,
                                  vmax=max(float(ca_ordinals.max()), 1.0),
                                  s=36, alpha=0.86, edgecolors="none")
        elif graph_type == "coordinate_acceleration":
            mappable = ax.hexbin(x, y, gridsize=48, mincnt=1, bins="log",
                                 cmap="magma", linewidths=0.0)
        else:
            raise ValueError(f"unknown graph type: {graph_type}")
        r_label = "undefined" if math.isnan(r_value) else f"{r_value:.3f}"
        ax.set_title(f"Replica {replica}: n={len(x):,}, r={r_label}")
        ax.grid(True, alpha=0.18)

    for ax in axes_flat[len(ordered):]:
        ax.set_visible(False)

    if not all_x:
        plt.close(fig)
        raise ValueError(f"no valid points available for {output_path.name}")

    pearson = _pearson_r(all_x, all_y)
    r_label = "undefined" if math.isnan(pearson) else f"{pearson:.3f}"
    fig.suptitle(f"{title}\nPooled Pearson r = {r_label}; n = {len(all_x):,}")
    fig.supxlabel(xlabel)
    fig.supylabel(ylabel)
    if mappable is not None:
        colorbar = fig.colorbar(mappable, ax=axes_flat[:len(ordered)].tolist(),
                                shrink=0.86, pad=0.02)
        if graph_type == "fluctuation":
            colorbar.set_label("C-alpha ordinal in domain")
        else:
            colorbar.set_label("Point density (log scale)")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return {
        "n_points": len(all_x),
        "n_replicas": len(replica_r),
        "pearson_r": pearson,
        "pearson_r_by_replica": json.dumps(replica_r, sort_keys=True),
        "plot_path": str(output_path),
    }


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    default_data_dir = project_root / "data_rotation_stage4_joint_v4" / "chunk_0003"
    default_plot_dir = project_root / "plots"

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=default_data_dir)
    parser.add_argument("--domain", required=True, help="mdCATH domain id, e.g. 1a02F00")
    parser.add_argument("--temperature", type=int, default=320)
    parser.add_argument("--replica", type=int, help="analyze only this replica; default is all")
    parser.add_argument(
        "--ca-index", type=int,
        help="optional zero-based C-alpha index; omit to analyze all C-alpha atoms",
    )
    parser.add_argument("--ps-per-frame", type=float, default=1000.0)
    parser.add_argument("--max-abs-coordinate", type=float, default=1.0e4)
    parser.add_argument("--min-protein-extent", type=float, default=1.0)
    parser.add_argument("--force-quarantine", type=Path)
    parser.add_argument("--coord-quarantine", type=Path)
    parser.add_argument(
        "--out", type=Path,
        help="output for the force-versus-fluctuation graph (default under plots/)",
    )
    parser.add_argument(
        "--acceleration-out", type=Path,
        help="output for the force-versus-coordinate-acceleration graph",
    )
    parser.add_argument("--csv-out", type=Path, help="optional CSV of all plotted points")
    parser.add_argument("--summary-csv", type=Path, help="summary CSV (default under plots/)")
    args = parser.parse_args()
    if args.ca_index is not None and args.ca_index < 0:
        parser.error("--ca-index must be zero or greater")
    if args.ps_per_frame <= 0:
        parser.error("--ps-per-frame must be positive")
    if args.max_abs_coordinate <= 0 or args.min_protein_extent < 0:
        parser.error("coordinate validation thresholds must be positive (extent may be zero)")

    ca_label = f"CA{args.ca_index}" if args.ca_index is not None else "allCA"
    stem = f"{args.domain}_T{args.temperature}_{ca_label}"
    args.out = args.out or default_plot_dir / f"{stem}_force_vs_fluctuation.png"
    args.acceleration_out = args.acceleration_out or default_plot_dir / (
        f"{stem}_force_vs_coordinate_acceleration.png"
    )
    args.summary_csv = args.summary_csv or default_plot_dir / f"{stem}_summary.csv"
    args.force_quarantine = args.force_quarantine or args.data_dir / "mdcath_force_quarantine.json"
    args.coord_quarantine = args.coord_quarantine or args.data_dir / "mdcath_coord_quarantine.json"
    return args


def main() -> int:
    import h5py
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args = _parse_args()
    shard_path = args.data_dir / f"mdcath_dataset_{args.domain}.h5"
    if not shard_path.is_file():
        raise FileNotFoundError(f"domain shard not found: {shard_path}")
    if args.ps_per_frame <= 0:
        raise ValueError("ps-per-frame must be positive")

    force_quarantine = _quarantine_file(args.force_quarantine)
    coord_quarantine = _quarantine_file(args.coord_quarantine)
    force_bad = set(str(key) for key in force_quarantine.get(args.domain, []))
    domain_coord_bad = coord_quarantine.get(args.domain, {})

    fluctuation_data: dict[str, dict[str, list]] = {}
    acceleration_data: dict[str, dict[str, list]] = {}
    point_rows: list[dict[str, Any]] = []
    n_ca_atoms = 0
    selected_ca_ordinals: list[int] = []
    selected_atom_indices: list[int] = []
    skipped: list[str] = []

    with h5py.File(shard_path, "r") as handle:
        if args.domain not in handle:
            raise KeyError(f"domain group {args.domain!r} not in {shard_path}")
        domain_group = handle[args.domain]
        pdb_text = _decode_text(domain_group["pdbProteinAtoms"][()])
        atom_names = _atom_names_from_pdb(pdb_text)
        ca_indices = [index for index, name in enumerate(atom_names) if name == "CA"]
        n_ca_atoms = len(ca_indices)
        if not n_ca_atoms:
            raise ValueError(f"domain {args.domain} has no C-alpha atoms")
        if args.ca_index is not None and args.ca_index >= n_ca_atoms:
            raise IndexError(
                f"--ca-index {args.ca_index} requested, but domain {args.domain} has "
                f"only {n_ca_atoms} C-alpha atoms"
            )
        selected_ca_ordinals = (
            list(range(n_ca_atoms)) if args.ca_index is None else [args.ca_index]
        )
        selected_atom_indices = [ca_indices[index] for index in selected_ca_ordinals]

        temperature_key = str(args.temperature)
        if temperature_key not in domain_group:
            available = sorted(key for key in domain_group if key.isdigit())
            raise KeyError(
                f"temperature {temperature_key} not in {args.domain}; available: {available}"
            )
        temperature_group = domain_group[temperature_key]
        replica_keys = sorted(
            (key for key in temperature_group if key.isdigit()), key=lambda value: int(value)
        )
        if args.replica is not None:
            requested = str(args.replica)
            if requested not in temperature_group:
                raise KeyError(f"replica {requested} not present at {temperature_key} K")
            replica_keys = [requested]

        coord_bad_for_temp: dict[str, set[int]] = {}
        if isinstance(domain_coord_bad, dict):
            for key, frames in domain_coord_bad.items():
                prefix = f"{temperature_key}/"
                if str(key).startswith(prefix):
                    coord_bad_for_temp[str(key)[len(prefix):]] = {
                        int(frame) for frame in frames
                    }

        for replica in replica_keys:
            trajectory_key = f"{temperature_key}/{replica}"
            if trajectory_key in force_bad:
                skipped.append(f"replica {replica}: force-quarantined")
                continue
            trajectory = temperature_group[replica]
            if "coords" not in trajectory or "forces" not in trajectory:
                skipped.append(f"replica {replica}: missing coords or forces")
                continue
            coords_ds, forces_ds = trajectory["coords"], trajectory["forces"]
            if coords_ds.shape != forces_ds.shape or coords_ds.shape[1:] != (len(atom_names), 3):
                skipped.append(
                    f"replica {replica}: incompatible shapes coords={coords_ds.shape}, "
                    f"forces={forces_ds.shape}, PDB atoms={len(atom_names)}"
                )
                continue

            quarantined_frames = coord_bad_for_temp.get(replica, set())
            try:
                fluctuation, n_pairs, valid_frames = _trajectory_fluctuation(
                    coords_ds,
                    quarantined_frames,
                    max_abs_coord=args.max_abs_coordinate,
                    min_extent=args.min_protein_extent,
                )
            except ValueError as exc:
                skipped.append(f"replica {replica}: {exc}")
                continue

            force_sum = np.zeros(len(selected_atom_indices), dtype=np.float64)
            force_count = np.zeros(len(selected_atom_indices), dtype=np.int64)
            for frame in valid_frames:
                force_frame = np.asarray(forces_ds[frame], dtype=np.float64)
                selected_forces = force_frame[selected_atom_indices]
                finite = np.isfinite(selected_forces).all(axis=1)
                force_sum[finite] += np.linalg.norm(selected_forces[finite], axis=1)
                force_count[finite] += 1

            force_means = np.divide(
                force_sum,
                force_count,
                out=np.full_like(force_sum, np.nan),
                where=force_count > 0,
            )
            fluct_replica = {"x": [], "y": [], "ca_ordinal": []}
            for ca_ordinal, raw_atom_index, mean_force in zip(
                selected_ca_ordinals, selected_atom_indices, force_means
            ):
                if not np.isfinite(mean_force):
                    continue
                sigma = float(fluctuation[raw_atom_index])
                fluct_replica["x"].append(float(mean_force))
                fluct_replica["y"].append(sigma)
                fluct_replica["ca_ordinal"].append(ca_ordinal)
                point_rows.append({
                    "graph_type": "force_vs_fluctuation",
                    "replica": int(replica),
                    "frame_index": "",
                    "ca_index": ca_ordinal,
                    "raw_atom_index": raw_atom_index,
                    "force_statistic": "mean_over_valid_frames",
                    "force_magnitude_kcal_mol_A": float(mean_force),
                    "fluctuation_sigma_A": sigma,
                    "coordinate_acceleration_magnitude_A_ps2": "",
                })
            fluctuation_data[replica] = fluct_replica

            acceleration_replica = {"x": [], "y": [], "ca_ordinal": []}
            dt = args.ps_per_frame
            for center in _valid_three_frame_centers(valid_frames):
                force_frame = np.asarray(forces_ds[center], dtype=np.float64)
                selected_forces = force_frame[selected_atom_indices]
                force_magnitudes = np.linalg.norm(selected_forces, axis=1)
                r_prev = np.asarray(coords_ds[center - 1], dtype=np.float64)
                r_center = np.asarray(coords_ds[center], dtype=np.float64)
                r_next = np.asarray(coords_ds[center + 1], dtype=np.float64)
                r_prev_aligned = _kabsch_align_to_reference(r_prev, r_center)
                r_next_aligned = _kabsch_align_to_reference(r_next, r_center)
                v_past = (r_center - r_prev_aligned) / dt
                v_future = (r_next_aligned - r_center) / dt
                acceleration = (v_future - v_past) / dt
                acceleration_magnitudes = np.linalg.norm(
                    acceleration[selected_atom_indices], axis=1
                )
                finite = (
                    np.isfinite(selected_forces).all(axis=1)
                    & np.isfinite(force_magnitudes)
                    & np.isfinite(acceleration_magnitudes)
                )
                for ca_ordinal, raw_atom_index, force_magnitude, acceleration_magnitude in zip(
                    np.asarray(selected_ca_ordinals)[finite],
                    np.asarray(selected_atom_indices)[finite],
                    force_magnitudes[finite],
                    acceleration_magnitudes[finite],
                ):
                    force_magnitude = float(force_magnitude)
                    acceleration_magnitude = float(acceleration_magnitude)
                    acceleration_replica["x"].append(force_magnitude)
                    acceleration_replica["y"].append(acceleration_magnitude)
                    acceleration_replica["ca_ordinal"].append(int(ca_ordinal))
                    point_rows.append({
                        "graph_type": "force_vs_coordinate_acceleration",
                        "replica": int(replica),
                        "frame_index": center,
                        "ca_index": int(ca_ordinal),
                        "raw_atom_index": int(raw_atom_index),
                        "force_statistic": "instantaneous_at_frame",
                        "force_magnitude_kcal_mol_A": force_magnitude,
                        "fluctuation_sigma_A": "",
                        "coordinate_acceleration_magnitude_A_ps2": acceleration_magnitude,
                    })
            acceleration_data[replica] = acceleration_replica
            print(
                f"replica {replica}: {len(valid_frames)} valid frames, {n_pairs} adjacent "
                f"pairs, {len(fluctuation_data[replica]['x'])} C-alpha fluctuation points, "
                f"{len(acceleration_replica['x'])} C-alpha/frame acceleration points",
                flush=True,
            )

    ca_description = (
        f"C-alpha #{args.ca_index} (raw atom {selected_atom_indices[0]})"
        if args.ca_index is not None
        else f"all {len(selected_ca_ordinals)} C-alpha atoms"
    )
    title = f"{args.domain}, {args.temperature} K, {ca_description}"
    fluctuation_stats = _plot_replica_panels(
        fluctuation_data,
        args.out,
        title=title,
        xlabel=r"Mean force magnitude across valid frames, $\langle |F_i(t)| \rangle_t$ "
               r"(kcal mol$^{-1}$ Å$^{-1}$)",
        ylabel=r"Trajectory fluctuation $\sigma_i$ (Å)",
        graph_type="fluctuation",
        np=np,
        plt=plt,
    )
    acceleration_stats = _plot_replica_panels(
        acceleration_data,
        args.acceleration_out,
        title=title,
        xlabel=r"Instantaneous force magnitude $|F_i(t)|$ (kcal mol$^{-1}$ Å$^{-1}$)",
        ylabel=r"Coordinate acceleration magnitude $|a_{coord,i}(t)|$ (Å ps$^{-2}$)",
        graph_type="coordinate_acceleration",
        np=np,
        plt=plt,
    )

    summary_rows = []
    for graph_type, stats in (
        ("force_vs_fluctuation", fluctuation_stats),
        ("force_vs_coordinate_acceleration", acceleration_stats),
    ):
        summary_rows.append({
            "domain": args.domain,
            "temperature": args.temperature,
            "ca_index": "all" if args.ca_index is None else args.ca_index,
            "raw_atom_index": "all" if args.ca_index is None else selected_atom_indices[0],
            "n_ca_atoms": len(selected_ca_ordinals),
            "graph_type": graph_type,
            **stats,
        })
    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    if args.csv_out:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "graph_type", "replica", "frame_index", "ca_index", "raw_atom_index",
            "force_statistic", "force_magnitude_kcal_mol_A", "fluctuation_sigma_A",
            "coordinate_acceleration_magnitude_A_ps2",
        ]
        with args.csv_out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(point_rows)

    print(f"selected {len(selected_ca_ordinals)} of {n_ca_atoms} C-alpha atoms")
    print(f"force vs fluctuation: {fluctuation_stats['n_points']:,} points, "
          f"Pearson r={fluctuation_stats['pearson_r']:.6g}")
    print(f"  -> {args.out}")
    print(f"force vs coordinate acceleration: {acceleration_stats['n_points']:,} points, "
          f"Pearson r={acceleration_stats['pearson_r']:.6g}")
    print(f"  -> {args.acceleration_out}")
    print(f"summary -> {args.summary_csv}")
    if args.csv_out:
        print(f"points -> {args.csv_out}")
    for item in skipped:
        print(f"skipped {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
