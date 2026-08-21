#!/usr/bin/env python3
"""Analyze slab-density and optional TITAN LLPS metrics across temperature.

Chart contract:
    Question: how do finite-condensate density/morphology and TITAN LLPS
    observables change with temperature, and how do WT/phos differ?
    Surface: static paper-style PNG/TIFF/PDF figures plus CSV summaries.
    Note: this is a finite-slab/droplet morphology workflow, not a strict
    binodal estimator unless a clear dense plateau and dilute plateau exist.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_TEMPERATURES = (290, 300, 310, 320, 330, 340, 350, 360, 370)
SPECIES_FILES = {
    "protein": "density_mass_protein.xvg",
    "rna": "density_mass_rna.xvg",
    "protein_rna": "density_mass_protein_rna.xvg",
}
AUTO_DENSITY_DIR_NAMES = (
    "gmx_density_1000ns",
    "gmx_density_1000ns_sparse10ns",
)
TITAN_TIMESERIES_COLUMNS = (
    "NumCondensates",
    "GiantCluster_ProChains",
    "GiantCluster_RnaChains",
    "Rg_Pro_Dense",
    "Rg_RNA_Dense",
)
SYSTEM_COLORS = {
    "wt": "#177e89",
    "unphos": "#177e89",
    "unphosphorylated": "#177e89",
    "phos": "#b84a32",
    "phosphorylated": "#b84a32",
}


@dataclass(frozen=True)
class SystemSpec:
    label: str
    root: Path


def parse_system_spec(raw: str) -> SystemSpec:
    if "=" not in raw:
        path = Path(raw)
        return SystemSpec(path.name or "system", path)
    label, path = raw.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"Empty system label in --system {raw!r}")
    return SystemSpec(label, Path(path))


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, stem: Path, dpi: int) -> list[Path]:
    outputs = [
        stem.with_suffix(".png"),
        stem.with_suffix(".pdf"),
        stem.with_suffix(".tiff"),
    ]
    fig.savefig(outputs[0], dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(outputs[1], bbox_inches="tight", facecolor="white")
    fig.savefig(
        outputs[2],
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)
    return outputs


def read_xvg(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows: list[tuple[float, float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line[0] in "#@":
                continue
            fields = line.split()
            if len(fields) >= 2:
                try:
                    rows.append((float(fields[0]), float(fields[1])))
                except ValueError:
                    continue
    if len(rows) < 5:
        raise ValueError(f"Profile has too few numeric rows: {path}")
    data = np.asarray(rows, dtype=float)
    return data[:, 0], data[:, 1]


def read_metadata(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def mean_sd(values: Iterable[float]) -> tuple[float, float]:
    array = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if array.size == 0:
        return float("nan"), float("nan")
    if array.size == 1:
        return float(array[0]), 0.0
    return float(np.mean(array)), float(np.std(array, ddof=1))


def first_last_width(x: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return 0.0
    selected = x[mask]
    return float(np.max(selected) - np.min(selected))


def profile_metrics(
    z_nm: np.ndarray,
    density: np.ndarray,
    dense_halfwidth_nm: float,
    dilute_edge_width_nm: float,
    center_mode: str,
) -> dict[str, float]:
    density = np.asarray(density, dtype=float)
    z_nm = np.asarray(z_nm, dtype=float)
    finite = np.isfinite(z_nm) & np.isfinite(density)
    z_nm = z_nm[finite]
    density = density[finite]
    if z_nm.size < 5:
        raise ValueError("Profile has fewer than five finite points")

    box_center = 0.5 * (float(z_nm[0]) + float(z_nm[-1]))
    positive = np.clip(density, 0.0, None)
    area = float(np.trapezoid(positive, z_nm))
    if center_mode == "density" and area > 0.0:
        center = float(np.trapezoid(z_nm * positive, z_nm) / area)
    else:
        center = box_center

    distance = z_nm - center
    radial = np.abs(distance)
    peak = float(np.max(density))
    edge_mask = (z_nm <= z_nm[0] + dilute_edge_width_nm) | (
        z_nm >= z_nm[-1] - dilute_edge_width_nm
    )
    dense_mask = radial <= dense_halfwidth_nm
    edge = float(np.mean(density[edge_mask])) if np.any(edge_mask) else float("nan")
    central = float(np.mean(density[dense_mask])) if np.any(dense_mask) else float("nan")
    contrast = peak - edge if np.isfinite(edge) else float("nan")

    if area > 0.0:
        variance = float(
            np.trapezoid(((z_nm - center) ** 2) * positive, z_nm) / area
        )
        weighted_sigma = math.sqrt(max(variance, 0.0))
    else:
        weighted_sigma = float("nan")

    half_level = edge + 0.5 * (peak - edge) if np.isfinite(edge) else 0.5 * peak
    ten_level = edge + 0.1 * (peak - edge) if np.isfinite(edge) else 0.1 * peak
    fwhm = first_last_width(z_nm, density >= half_level)
    width_10pct = first_last_width(z_nm, density >= ten_level)

    return {
        "Center_nm": center,
        "BoxCenter_nm": box_center,
        "Peak_kg_m3": peak,
        "CentralDensity_kg_m3": central,
        "EdgeDensity_kg_m3": edge,
        "DensityContrast_kg_m3": contrast,
        "ArealDensity_kg_m3_nm": area,
        "WeightedSigma_nm": weighted_sigma,
        "FWHM_nm": fwhm,
        "Width10pct_nm": width_10pct,
    }


def summarize_blocks(
    full_path: Path,
    block_paths: list[Path],
    dense_halfwidth_nm: float,
    dilute_edge_width_nm: float,
    center_mode: str,
) -> tuple[dict[str, float], dict[str, tuple[float, float]], tuple[np.ndarray, np.ndarray]]:
    z_nm, density = read_xvg(full_path)
    full = profile_metrics(z_nm, density, dense_halfwidth_nm, dilute_edge_width_nm, center_mode)
    block_metrics: list[dict[str, float]] = []
    for block_path in block_paths:
        block_z, block_density = read_xvg(block_path)
        block_metrics.append(
            profile_metrics(
                block_z,
                block_density,
                dense_halfwidth_nm,
                dilute_edge_width_nm,
                center_mode,
            )
        )
    summaries = {
        key: mean_sd(metric[key] for metric in block_metrics)
        for key in full
        if block_metrics
    }
    return full, summaries, (z_nm, density)


def density_directory_candidates(raw: str) -> tuple[str, ...]:
    """Return density-output directories in preference order."""
    if raw.strip().lower() == "auto":
        return AUTO_DENSITY_DIR_NAMES
    candidates = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not candidates:
        raise ValueError("density directory name must not be empty")
    return candidates


def resolve_density_directory(root: Path, temperature: int, candidates: tuple[str, ...]) -> Path:
    """Pick the complete density set covering the longest recorded window."""
    temperature_root = root / str(temperature)
    valid: list[tuple[float, int, Path]] = []
    for index, name in enumerate(candidates):
        candidate = temperature_root / name
        if all((candidate / filename).is_file() for filename in SPECIES_FILES.values()):
            metadata = read_metadata(candidate / "density_run_metadata.txt")
            try:
                window_ps = float(metadata.get("end_ps", "nan")) - float(
                    metadata.get("start_ps", "nan")
                )
            except ValueError:
                window_ps = 0.0
            valid.append((window_ps if np.isfinite(window_ps) else 0.0, index, candidate))
    if valid:
        # Prefer the longest window; retain user-specified priority for ties.
        return max(valid, key=lambda item: (item[0], -item[1]))[2]
    return temperature_root / candidates[0]


def collect_density_records(
    systems: list[SystemSpec],
    temperatures: tuple[int, ...],
    density_dir_name: str,
    dense_halfwidth_nm: float,
    dilute_edge_width_nm: float,
    center_mode: str,
) -> tuple[list[dict[str, object]], dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]]]:
    records: list[dict[str, object]] = []
    profiles: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}
    candidates = density_directory_candidates(density_dir_name)
    for system in systems:
        for temperature in temperatures:
            density_dir = resolve_density_directory(system.root, temperature, candidates)
            metadata = read_metadata(density_dir / "density_run_metadata.txt")
            for species, filename in SPECIES_FILES.items():
                full_path = density_dir / filename
                block_dir = density_dir / "blocks"
                block_paths = sorted(block_dir.glob(f"block*_{filename}"))
                if not full_path.is_file():
                    continue
                if not block_paths:
                    print(f"Warning: {system.label} {temperature} K {species}: no blocks found")
                full, blocks, profile = summarize_blocks(
                    full_path,
                    block_paths,
                    dense_halfwidth_nm,
                    dilute_edge_width_nm,
                    center_mode,
                )
                profiles[(system.label, species, temperature)] = profile
                row: dict[str, object] = {
                    "System": system.label,
                    "Temperature_K": temperature,
                    "Species": species,
                    "DensityDir": str(density_dir),
                    "Blocks": len(block_paths),
                    "Start_ps": metadata.get("start_ps", ""),
                    "End_ps": metadata.get("end_ps", ""),
                    "Window_ps": (
                        float(metadata["end_ps"]) - float(metadata["start_ps"])
                        if metadata.get("start_ps") and metadata.get("end_ps")
                        else ""
                    ),
                    "RequestedStride_ps": metadata.get("stride_ps", ""),
                    "FrameSkip": metadata.get("frame_skip", "0"),
                }
                for key, value in full.items():
                    row[f"{key}_full"] = value
                    mean, sd = blocks.get(key, (float("nan"), float("nan")))
                    row[f"{key}_block_mean"] = mean
                    row[f"{key}_block_sd"] = sd
                records.append(row)
    return records, profiles


def density_window_ns(row: dict[str, object]) -> float:
    """Return the analysed density window in ns, or NaN when unavailable."""
    try:
        window_ps = float(row.get("Window_ps", float("nan")))
    except (TypeError, ValueError):
        return float("nan")
    return window_ps * 0.001 if np.isfinite(window_ps) else float("nan")


def filter_density_by_window(
    rows: list[dict[str, object]],
    profiles: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]],
    systems: list[SystemSpec],
    temperatures: tuple[int, ...],
    min_window_ns: float,
) -> tuple[
    list[dict[str, object]],
    dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]],
    tuple[int, ...],
    list[str],
]:
    """Retain complete, sufficiently sampled temperature points for plotting.

    A direct WT/phosphorylated comparison must use the same valid temperatures
    in both systems.  Raw records remain available in a separate CSV.
    """
    if min_window_ns <= 0.0:
        return rows, profiles, temperatures, []

    required_species = set(SPECIES_FILES)
    available: dict[tuple[str, int], dict[str, dict[str, object]]] = {}
    for row in rows:
        key = (str(row["System"]), int(row["Temperature_K"]))
        available.setdefault(key, {})[str(row["Species"])] = row

    valid_keys: set[tuple[str, int]] = set()
    exclusions: list[str] = []
    for system in systems:
        for temperature in temperatures:
            key = (system.label, temperature)
            species_rows = available.get(key, {})
            missing = sorted(required_species - set(species_rows))
            short = sorted(
                species
                for species, row in species_rows.items()
                if not np.isfinite(density_window_ns(row))
                or density_window_ns(row) < min_window_ns
            )
            if missing or short:
                details: list[str] = []
                if missing:
                    details.append(f"missing {','.join(missing)}")
                if short:
                    window = density_window_ns(next(iter(species_rows.values())))
                    details.append(f"window {window:.1f} ns < {min_window_ns:.1f} ns ({','.join(short)})")
                exclusions.append(f"{system.label} {temperature} K: {'; '.join(details)}")
                continue
            valid_keys.add(key)

    if len(systems) > 1:
        retained_temperatures = tuple(
            temperature
            for temperature in temperatures
            if all((system.label, temperature) in valid_keys for system in systems)
        )
        for temperature in temperatures:
            if temperature not in retained_temperatures:
                exclusions.append(
                    f"comparison {temperature} K: removed because at least one system lacks a complete {min_window_ns:.1f}-ns window"
                )
    else:
        retained_temperatures = tuple(
            temperature
            for temperature in temperatures
            if (systems[0].label, temperature) in valid_keys
        )

    allowed = {
        (system.label, temperature)
        for system in systems
        for temperature in retained_temperatures
    }
    filtered_rows = [
        row
        for row in rows
        if (str(row["System"]), int(row["Temperature_K"])) in allowed
    ]
    filtered_profiles = {
        key: profile
        for key, profile in profiles.items()
        if (key[0], key[2]) in allowed
    }
    return filtered_rows, filtered_profiles, retained_temperatures, exclusions


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def system_color(label: str) -> str:
    return SYSTEM_COLORS.get(label.strip().lower(), "#315b7d")


def select_rows(
    rows: list[dict[str, object]],
    species: str,
    metric: str,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    grouped: dict[str, list[tuple[float, float, float]]] = {}
    mean_key = f"{metric}_block_mean"
    sd_key = f"{metric}_block_sd"
    full_key = f"{metric}_full"
    for row in rows:
        if row.get("Species") != species:
            continue
        label = str(row["System"])
        temp = float(row["Temperature_K"])
        value = row.get(mean_key, row.get(full_key, float("nan")))
        sd = row.get(sd_key, 0.0)
        try:
            y = float(value)
            err = float(sd)
        except (TypeError, ValueError):
            continue
        if np.isfinite(y):
            grouped.setdefault(label, []).append((temp, y, err if np.isfinite(err) else 0.0))
    output: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for label, values in grouped.items():
        values = sorted(values)
        output[label] = (
            np.asarray([v[0] for v in values], dtype=float),
            np.asarray([v[1] for v in values], dtype=float),
            np.asarray([v[2] for v in values], dtype=float),
        )
    return output


def plot_metric_axis(
    axis: plt.Axes,
    data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    title: str,
    ylabel: str,
) -> None:
    for label, (temperature, value, error) in data.items():
        axis.errorbar(
            temperature,
            value,
            yerr=error,
            marker="o",
            markersize=4.0,
            linewidth=1.6,
            capsize=2.5,
            color=system_color(label),
            label=label,
        )
    axis.set_title(title)
    axis.set_xlabel("Temperature (K)")
    axis.set_ylabel(ylabel)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def make_density_summary_figure(
    rows: list[dict[str, object]],
    outdir: Path,
    dpi: int,
) -> list[Path]:
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 5.1))
    panels = [
        ("protein", "Peak_kg_m3", "Protein peak density", r"Density (kg m$^{-3}$)"),
        ("protein", "FWHM_nm", "Protein FWHM", "Width (nm)"),
        ("rna", "Peak_kg_m3", "RNA peak density", r"Density (kg m$^{-3}$)"),
        ("rna", "FWHM_nm", "RNA FWHM", "Width (nm)"),
    ]
    for label, axis, (species, metric, title, ylabel) in zip("ABCD", axes.flat, panels):
        plot_metric_axis(axis, select_rows(rows, species, metric), title, ylabel)
        axis.text(-0.14, 1.05, label, transform=axis.transAxes, fontsize=12, fontweight="bold")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.005),
            ncol=min(len(labels), 3),
            frameon=False,
        )
    fig.suptitle(
        "Finite slab/droplet density morphology from 1000 ns",
        fontsize=10,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.93), h_pad=1.8, w_pad=2.0)
    return save_figure(fig, outdir / "fig_slab_density_morphology_vs_temperature", dpi)


def make_density_selected_figure(
    rows: list[dict[str, object]],
    profiles: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]],
    systems: list[SystemSpec],
    temperatures: tuple[int, ...],
    outdir: Path,
    dpi: int,
) -> list[Path]:
    """Create a manuscript candidate using FWHM plus its physical illustration."""
    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.9))
    panels = [
        ("protein", "FWHM_nm", "Protein FWHM", "Width (nm)"),
        ("rna", "FWHM_nm", "RNA FWHM", "Width (nm)"),
    ]
    for label, axis, (species, metric, title, ylabel) in zip("AB", axes[:2], panels):
        plot_metric_axis(axis, select_rows(rows, species, metric), title, ylabel)
        axis.text(-0.16, 1.06, label, transform=axis.transAxes, fontsize=12, fontweight="bold")

    # Show the measurement in the temperature where the protein widths diverge.
    illustration_temperature = 360 if 360 in temperatures else temperatures[-1]
    axis = axes[2]
    for system in systems:
        profile = profiles.get((system.label, "protein", illustration_temperature))
        if profile is None:
            continue
        distance, density = centered_profile(profile)
        color = system_color(system.label)
        axis.plot(distance, density, linewidth=1.35, color=color, label=system.label)
        peak = float(np.nanmax(density)) if density.size else 0.0
        if peak <= 0.0:
            continue
        half_peak = 0.5 * peak
        within_half = density >= half_peak
        if not np.any(within_half):
            continue
        start = float(np.min(distance[within_half]))
        end = float(np.max(distance[within_half]))
        # The translucent vertical band is the exact x-range contributing to FWHM.
        axis.axvspan(
            start,
            end,
            facecolor=color,
            edgecolor=color,
            alpha=0.18,
            linewidth=0.9,
            zorder=0,
        )
    axis.set_title(f"Protein profile and FWHM at {illustration_temperature} K")
    axis.set_xlabel("Distance from density center (nm)")
    axis.set_ylabel(r"Mass density (kg m$^{-3}$)")
    axis.set_xlim(*profile_xlim(profiles, "protein"))
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.text(-0.16, 1.06, "C", transform=axis.transAxes, fontsize=12, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=min(len(labels), 3),
            frameon=False,
        )
    fig.suptitle(
        "Condensate width from slab density profiles",
        fontsize=10,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.13, 1, 0.90), w_pad=2.0)
    return save_figure(fig, outdir / "fig_slab_density_morphology_selected", dpi)


def centered_profile(profile: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    z_nm, density = profile
    positive = np.clip(density, 0.0, None)
    area = float(np.trapezoid(positive, z_nm))
    center = (
        float(np.trapezoid(z_nm * positive, z_nm) / area)
        if area > 0.0
        else 0.5 * (z_nm[0] + z_nm[-1])
    )
    return z_nm - center, density


def profile_xlim(
    profiles: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]],
    species: str,
) -> tuple[float, float]:
    extents: list[float] = []
    for (_, profile_species, _), profile in profiles.items():
        if profile_species != species:
            continue
        distance, density = centered_profile(profile)
        peak = float(np.nanmax(density)) if density.size else 0.0
        support = np.abs(distance[density >= 0.01 * peak]) if peak > 0.0 else np.array([])
        if support.size:
            extents.append(float(np.max(support)))
    extent = max(8.0, 1.25 * max(extents, default=8.0))
    return -extent, extent


def make_profiles_by_temperature(
    profiles: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]],
    systems: list[SystemSpec],
    temperatures: tuple[int, ...],
    outdir: Path,
    dpi: int,
) -> list[Path]:
    """Show direct WT/phosphorylated profile comparisons at each temperature."""
    if len(systems) < 2:
        return []
    configure_style()
    output: list[Path] = []
    for species, species_label in (("protein", "Protein"), ("rna", "RNA")):
        fig, axes = plt.subplots(3, 3, figsize=(7.3, 6.6), sharex=True, sharey=True)
        xlim = profile_xlim(profiles, species)
        any_profile = False
        for axis, temperature, panel_label in zip(axes.flat, temperatures, "ABCDEFGHI"):
            for system in systems:
                profile = profiles.get((system.label, species, temperature))
                if profile is None:
                    continue
                distance, density = centered_profile(profile)
                axis.plot(
                    distance,
                    density,
                    linewidth=1.45,
                    color=system_color(system.label),
                    label=system.label,
                )
                any_profile = True
            axis.set_title(f"{temperature} K")
            axis.set_xlim(*xlim)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.text(-0.15, 1.05, panel_label, transform=axis.transAxes, fontsize=10, fontweight="bold")
        for axis in axes[-1, :]:
            axis.set_xlabel("Distance from density center (nm)")
        for axis in axes[:, 0]:
            axis.set_ylabel(r"Mass density (kg m$^{-3}$)")
        if not any_profile:
            plt.close(fig)
            continue
        handles, labels = axes.flat[0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.005),
                ncol=min(len(labels), 3),
                frameon=False,
            )
        fig.suptitle(
            f"{species_label} density profiles: WT versus phosphorylated",
            fontsize=10,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout(rect=(0, 0.07, 1, 0.95), h_pad=1.6, w_pad=1.4)
        output.extend(
            save_figure(fig, outdir / f"fig_slab_{species}_profiles_by_temperature", dpi)
        )
    return output


def make_profile_overlay_figure(
    profiles: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]],
    systems: list[SystemSpec],
    temperatures: tuple[int, ...],
    outdir: Path,
    dpi: int,
) -> list[Path]:
    available_systems = [
        system for system in systems
        if any((system.label, "protein", temp) in profiles for temp in temperatures)
    ]
    if not available_systems:
        return []
    configure_style()
    nrows = len(available_systems)
    fig, axes = plt.subplots(
        nrows,
        2,
        figsize=(7.3, max(3.35, 2.55 * nrows)),
        squeeze=False,
        sharex=True,
        sharey="col",
    )
    cmap = plt.cm.inferno
    present_temps = [
        temp for temp in temperatures
        if any((system.label, "protein", temp) in profiles for system in available_systems)
    ]
    temp_to_color = {
        temp: cmap(0.12 + 0.76 * i / max(1, len(present_temps) - 1))
        for i, temp in enumerate(present_temps)
    }
    for row_index, system in enumerate(available_systems):
        for col_index, species in enumerate(("protein", "rna")):
            axis = axes[row_index, col_index]
            for temp in temperatures:
                key = (system.label, species, temp)
                if key not in profiles:
                    continue
                z_nm, density = profiles[key]
                positive = np.clip(density, 0.0, None)
                area = float(np.trapezoid(positive, z_nm))
                center = (
                    float(np.trapezoid(z_nm * positive, z_nm) / area)
                    if area > 0
                    else 0.5 * (z_nm[0] + z_nm[-1])
                )
                axis.plot(z_nm - center, density, linewidth=1.2, color=temp_to_color[temp], label=f"{temp} K")
            species_label = "RNA" if species == "rna" else "protein"
            axis.set_title(f"{system.label} {species_label}")
            axis.set_xlabel("Distance from density center (nm)")
            axis.set_ylabel(r"Mass density (kg m$^{-3}$)")
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.015),
            ncol=min(len(labels), 9),
            frameon=False,
        )
    fig.suptitle("Temperature-dependent density profiles", fontsize=10, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0.18, 1, 0.93), h_pad=1.7, w_pad=1.8)
    return save_figure(fig, outdir / "fig_slab_density_profile_overlay", dpi)


def try_float(raw: str) -> float | None:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def load_numeric_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.DictReader(row for row in handle if row.strip() and not row.lstrip().startswith("#"))
        if reader.fieldnames is None:
            return {}
        columns: dict[str, list[float]] = {field: [] for field in reader.fieldnames}
        for row in reader:
            for field in reader.fieldnames:
                value = try_float(row.get(field, ""))
                columns[field].append(value if value is not None else float("nan"))
    return {key: np.asarray(values, dtype=float) for key, values in columns.items()}


def load_numeric_whitespace(path: Path) -> dict[str, np.ndarray]:
    rows: list[list[float]] = []
    header: list[str] | None = None
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            numeric = [try_float(field) for field in fields]
            if any(value is None for value in numeric):
                header = fields
                continue
            rows.append([float(value) for value in numeric if value is not None])
    if not rows:
        return {}
    width = min(len(row) for row in rows)
    array = np.asarray([row[:width] for row in rows], dtype=float)
    if header is None or len(header) < width:
        header = [f"col{i}" for i in range(width)]
    return {header[i]: array[:, i] for i in range(width)}


def load_table(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        return {}
    if path.suffix.lower() == ".csv":
        return load_numeric_csv(path)
    return load_numeric_whitespace(path)


def find_titan_dir(temp_dir: Path, titan_dir_name: str) -> Path | None:
    candidates = [
        temp_dir / titan_dir_name,
        temp_dir / "1000ns_",
        temp_dir / "1000_1500ns",
        temp_dir,
    ]
    for candidate in candidates:
        if (candidate / "llps_dbscan_timeseries.csv").is_file() or (candidate / "llps_timeseries.dat").is_file():
            return candidate
    return None


def time_mask(table: dict[str, np.ndarray], titan_start_ns: float) -> np.ndarray:
    for key, scale in (("Time_ns", 1.0), ("time_ns", 1.0), ("Time_ps", 0.001), ("time_ps", 0.001)):
        if key in table:
            time_ns = table[key] * scale
            return np.isfinite(time_ns) & (time_ns >= titan_start_ns)
    first = next(iter(table.values()))
    return np.isfinite(first)


def collect_titan_records(
    systems: list[SystemSpec],
    temperatures: tuple[int, ...],
    titan_dir_name: str,
    titan_start_ns: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for system in systems:
        for temperature in temperatures:
            titan_dir = find_titan_dir(system.root / str(temperature), titan_dir_name)
            if titan_dir is None:
                continue
            table = load_table(titan_dir / "llps_dbscan_timeseries.csv")
            source = "llps_dbscan_timeseries.csv"
            if not table:
                table = load_table(titan_dir / "llps_timeseries.dat")
                source = "llps_timeseries.dat"
            if not table:
                continue
            mask = time_mask(table, titan_start_ns)
            row: dict[str, object] = {
                "System": system.label,
                "Temperature_K": temperature,
                "TitanDir": str(titan_dir),
                "Source": source,
                "Samples": int(np.count_nonzero(mask)),
            }
            for column in TITAN_TIMESERIES_COLUMNS:
                if column not in table:
                    continue
                values = table[column][mask]
                values = values[np.isfinite(values)]
                if values.size == 0:
                    continue
                row[f"{column}_mean"] = float(np.mean(values))
                row[f"{column}_sd"] = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
            rows.append(row)
    return rows


def select_titan_metric(
    rows: list[dict[str, object]],
    metric: str,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    grouped: dict[str, list[tuple[float, float, float]]] = {}
    for row in rows:
        mean_key = f"{metric}_mean"
        if mean_key not in row:
            continue
        label = str(row["System"])
        try:
            temp = float(row["Temperature_K"])
            value = float(row[mean_key])
            sd = float(row.get(f"{metric}_sd", 0.0))
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            grouped.setdefault(label, []).append((temp, value, sd if np.isfinite(sd) else 0.0))
    output: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for label, values in grouped.items():
        values = sorted(values)
        output[label] = (
            np.asarray([v[0] for v in values], dtype=float),
            np.asarray([v[1] for v in values], dtype=float),
            np.asarray([v[2] for v in values], dtype=float),
        )
    return output


def make_titan_figure(rows: list[dict[str, object]], outdir: Path, dpi: int) -> list[Path]:
    if not rows:
        return []
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 5.1))
    panels = [
        ("GiantCluster_ProChains", "Protein in giant cluster", "Chains"),
        ("GiantCluster_RnaChains", "RNA in giant cluster", "Chains"),
        ("Rg_RNA_Dense", "Dense-phase RNA Rg", "Rg (nm)"),
        ("NumCondensates", "Condensate number", "Count"),
    ]
    any_plotted = False
    for label, axis, (metric, title, ylabel) in zip("ABCD", axes.flat, panels):
        data = select_titan_metric(rows, metric)
        if data:
            any_plotted = True
        plot_metric_axis(axis, data, title, ylabel)
        axis.text(-0.14, 1.05, label, transform=axis.transAxes, fontsize=12, fontweight="bold")
    if not any_plotted:
        plt.close(fig)
        return []
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 3), frameon=False)
    fig.suptitle("TITAN LLPS observables from 1000 ns", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.91), h_pad=1.8, w_pad=2.0)
    return save_figure(fig, outdir / "fig_titan_llps_temperature_metrics", dpi)


def write_notes(
    path: Path,
    density_rows: list[dict[str, object]],
    titan_rows: list[dict[str, object]],
    systems: list[SystemSpec],
    density_dir_name: str,
    titan_dir_name: str,
    min_window_ns: float,
    excluded_density_points: list[str],
    titan_comparison_skipped: bool,
) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("Slab LLPS temperature analysis notes\n")
        handle.write("====================================\n\n")
        handle.write("Interpretation guardrail:\n")
        handle.write("- These metrics describe finite slab/droplet morphology, not a formal binodal, unless profiles show stable dense and dilute plateaus.\n")
        handle.write("- Dilute density near zero means the system remains condensed in the sampled box/time window.\n\n")
        handle.write("Systems:\n")
        for system in systems:
            handle.write(f"- {system.label}: {system.root}\n")
        handle.write(f"\nGROMACS density directory name: {density_dir_name}\n")
        handle.write(f"Minimum retained density window: {min_window_ns:.1f} ns\n")
        handle.write(f"TITAN LLPS directory name: {titan_dir_name}\n")
        handle.write(f"Density records: {len(density_rows)}\n")
        handle.write(f"TITAN LLPS records: {len(titan_rows)}\n")
        if excluded_density_points:
            handle.write("\nExcluded density points:\n")
            for item in excluded_density_points:
                handle.write(f"- {item}\n")
        if titan_comparison_skipped:
            handle.write("\nSkipped direct TITAN figure because not every system supplied matching TITAN LLPS records.\n")
        if not titan_rows:
            handle.write("\nNo TITAN LLPS time-series were found yet. Run run_wt_titan_llps_temperature.sh first if LLPS metrics are needed.\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--system",
        action="append",
        required=True,
        help="System spec as Label=/path/to/slab. Use twice for WT vs phos comparison.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--temperatures", type=int, nargs="+", default=DEFAULT_TEMPERATURES)
    parser.add_argument(
        "--density-dir-name",
        default="auto",
        help=(
            "Density directory or comma-separated priority list. "
            "Use auto to prefer gmx_density_1000ns and then the sparse fallback."
        ),
    )
    parser.add_argument("--titan-dir-name", default="titan_llps_1000ns")
    parser.add_argument("--titan-start-ns", type=float, default=1000.0)
    parser.add_argument(
        "--min-window-ns",
        type=float,
        default=100.0,
        help="Minimum analysed density window retained for figures (default: 100 ns; use 0 for exploratory output).",
    )
    parser.add_argument("--dense-halfwidth-nm", type=float, default=10.0)
    parser.add_argument("--dilute-edge-width-nm", type=float, default=15.0)
    parser.add_argument("--center-mode", choices=("density", "box"), default="density")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()

    systems = [parse_system_spec(raw) for raw in args.system]
    temperatures = tuple(args.temperatures)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw_density_rows, raw_profiles = collect_density_records(
        systems,
        temperatures,
        args.density_dir_name,
        args.dense_halfwidth_nm,
        args.dilute_edge_width_nm,
        args.center_mode,
    )
    if not raw_density_rows:
        raise RuntimeError("No GROMACS density profiles were found. Run the density workflow first.")

    density_rows, profiles, retained_temperatures, excluded_density_points = filter_density_by_window(
        raw_density_rows,
        raw_profiles,
        systems,
        temperatures,
        args.min_window_ns,
    )
    if not density_rows:
        raise RuntimeError("No density profiles passed --min-window-ns. Lower the threshold only for exploratory output.")

    density_csv = args.output_dir / "slab_density_profile_metrics.csv"
    write_csv(args.output_dir / "slab_density_profile_metrics_all.csv", raw_density_rows)
    write_csv(density_csv, density_rows)
    make_density_summary_figure(density_rows, args.output_dir, args.dpi)
    make_density_selected_figure(
        density_rows,
        profiles,
        systems,
        retained_temperatures,
        args.output_dir,
        args.dpi,
    )
    make_profile_overlay_figure(profiles, systems, retained_temperatures, args.output_dir, args.dpi)
    make_profiles_by_temperature(profiles, systems, retained_temperatures, args.output_dir, args.dpi)

    titan_rows = collect_titan_records(
        systems,
        retained_temperatures,
        args.titan_dir_name,
        args.titan_start_ns,
    )
    titan_csv = args.output_dir / "titan_llps_temperature_metrics.csv"
    write_csv(titan_csv, titan_rows)
    titan_labels = {str(row["System"]) for row in titan_rows}
    titan_comparison_skipped = len(systems) > 1 and titan_labels != {system.label for system in systems}
    if not titan_comparison_skipped:
        make_titan_figure(titan_rows, args.output_dir, args.dpi)
    write_notes(
        args.output_dir / "slab_llps_temperature_notes.txt",
        density_rows,
        titan_rows,
        systems,
        args.density_dir_name,
        args.titan_dir_name,
        args.min_window_ns,
        excluded_density_points,
        titan_comparison_skipped,
    )

    print(f"Wrote {density_csv}")
    if titan_rows:
        print(f"Wrote {titan_csv}")
    else:
        print("No TITAN LLPS time-series found; skipped TITAN LLPS figure.")
    print(f"Output directory: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
