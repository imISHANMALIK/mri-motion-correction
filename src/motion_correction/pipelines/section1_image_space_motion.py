"""
section1_image_space_motion.py
================================

WHAT THIS PIPELINE DOES (plain-language summary)
----------------------------------------------------
The raw HDF5 file already contains a clean, fully-reconstructed brain image
for every slice (``reconstruction_rss``). This pipeline takes ONE such
slice and corrupts it with realistic, randomly-sampled rigid motion -- a
fresh (rotation, translation) draw from a literature-informed Gaussian
distribution every time a pose is needed, at severities from "None" to
"Severe". It never touches k-space or individual coils; everything happens
directly on the already-finished picture. This is the cheapest and least
physically realistic way to simulate motion in this project (compare with
Section 2, which works on raw per-coil k-space instead) -- but it is a
useful, fast baseline, and Section 3 later checks quantitatively how close
this shortcut is to the more expensive, more realistic route.

PIPELINE STAGES
-----------------
    1. Load the RSS reconstruction volume and the scan's pixel spacing.
    2. Build the severity table (six Gaussian sigma bands).
    3. For every severity: draw one fresh pose, corrupt the demo slice,
       save the resulting image.
    4. Save one combined "severity sweep" grid of all six results.
    5. Prove that resampling the same severity never gives the same pose
       twice, with a 300-draws-per-level scatter plot.
"""

from __future__ import annotations

from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from motion_correction.config import Section1Config
from motion_correction.core.motion_sampler import GaussianMotionSampler, MotionPose
from motion_correction.core.motion_severity import MotionSeverityTable
from motion_correction.core.rigid_motion import RigidMotionModel
from motion_correction.io.dataset import FastMRIBrainDataset
from motion_correction.pipelines.base import BasePipeline


class Section1ImageSpaceMotionPipeline(BasePipeline):
    """Corrupts one RSS-reconstructed brain slice with realistic rigid
    motion, directly in image space, at six severity levels.

    Parameters
    ----------
    config : Section1Config
        See ``config.py`` for every adjustable setting (which slice, RNG
        seed, severity levels, output location, ...).
    """

    SECTION_TITLE = "Section 1 -- Image-Space Rigid Motion on the RSS Reconstruction"

    def __init__(self, config: Section1Config):
        super().__init__(config)
        self.config: Section1Config = config
        self._rigid_motion = RigidMotionModel()

    def run(self) -> Dict[str, Any]:
        """Execute every stage of the pipeline and return a small summary
        dictionary (also printed as a human-readable banner)."""
        self._print_start_banner()

        dataset = FastMRIBrainDataset(self.config.paths.h5_path)
        clean_slice_image, geometry = self._load_demo_slice(dataset)

        severity_table = MotionSeverityTable(
            levels=self.config.severity_levels,
            pixel_spacing_mm=geometry.pixel_spacing_mm,
        )
        print(f"   Pixel spacing (from header): {geometry.pixel_spacing_mm:.4f} mm/px")
        print(severity_table.to_dataframe().to_string(index=False))

        realized_poses, corrupted_images = self._apply_motion_at_every_severity(
            clean_slice_image, severity_table
        )
        self._save_severity_sweep_grid(corrupted_images, realized_poses)
        self._save_resampling_proof(severity_table)

        self._print_completion_banner([
            f"Demo slice {self.config.demo_slice} | {len(severity_table)} motion severity "
            f"levels | each pose a fresh N(0, sigma) draw (RNG seed {self.config.rng_seed})",
        ])

        return {
            "realized_poses": realized_poses,
            "corrupted_images": corrupted_images,
            "pixel_spacing_mm": geometry.pixel_spacing_mm,
        }

    # ------------------------------------------------------------------ #
    #  Stage 1: load data
    # ------------------------------------------------------------------ #

    def _load_demo_slice(self, dataset: FastMRIBrainDataset):
        """Load the full RSS volume, validate the configured demo slice
        index, and return that one slice plus the scan geometry."""
        print("\U0001F4C2 Loading HDF5 ...")
        rss_volume = dataset.read_rss_volume()   # float32, (n_slices, H, W)
        n_slices = rss_volume.shape[0]

        if not (0 <= self.config.demo_slice < n_slices):
            raise IndexError(
                f"demo_slice={self.config.demo_slice} out of range for {n_slices} slices"
            )

        geometry = dataset.read_scan_geometry()
        clean_slice_image = rss_volume[self.config.demo_slice]

        print(f"✅ Loaded RSS volume | shape {rss_volume.shape} | "
              f"{n_slices} slices, {rss_volume.shape[1]}x{rss_volume.shape[2]} px")
        return clean_slice_image, geometry

    # ------------------------------------------------------------------ #
    #  Stage 2: apply motion at every severity, save individual images
    # ------------------------------------------------------------------ #

    def _apply_motion_at_every_severity(self, clean_image: np.ndarray, severity_table: MotionSeverityTable):
        """For every severity level, draw ONE fresh pose and corrupt the
        demo slice with it, saving the result to its own PNG.

        Because the pose is resampled from the Gaussian distribution every
        time, running this again with the same RNG seed reproduces the
        same severities but (unless the seed is unchanged) different exact
        poses -- the seed only exists so this run's saved figures are
        reproducible, not to make severity mean one fixed pose.
        """
        sampler = GaussianMotionSampler(
            pixel_spacing_mm=severity_table.pixel_spacing_mm,
            rng=np.random.default_rng(self.config.rng_seed),
        )

        realized_poses: Dict[str, MotionPose] = {}
        corrupted_images: Dict[str, np.ndarray] = {}

        for level in severity_table:
            pose = sampler.sample(level)
            corrupted_image = self._rigid_motion.apply(clean_image, *pose.as_tuple())

            realized_poses[level.name] = pose
            corrupted_images[level.name] = corrupted_image

            self._save_single_severity_image(level.name, corrupted_image, pose)

        realized_df = pd.DataFrame([
            {"name": name, **pose.__dict__} for name, pose in realized_poses.items()
        ])
        print("\nRealized (sampled) poses for this run:")
        print(realized_df.to_string(index=False))

        return realized_poses, corrupted_images

    def _save_single_severity_image(self, level_name: str, image: np.ndarray, pose: MotionPose) -> None:
        slug = self._slug(level_name)
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        self._plotter.draw_image_panel(
            ax, image,
            title=f"{level_name} ({pose.rotation_deg:+.2f}°, "
                  f"({pose.translation_x_px:+.2f}, {pose.translation_y_px:+.2f}) px)",
        )
        output_path = f"{self.config.output_dir}/rss_motion_{slug}.png"
        self._record_saved_file(self._plotter.save(fig, output_path))

    # ------------------------------------------------------------------ #
    #  Stage 3: the combined severity-sweep grid
    # ------------------------------------------------------------------ #

    def _save_severity_sweep_grid(self, corrupted_images: Dict[str, np.ndarray], realized_poses: Dict[str, MotionPose]) -> None:
        names = list(corrupted_images.keys())
        fig, axes = plt.subplots(1, len(names), figsize=(3.3 * len(names), 4.0))
        fig.suptitle(
            f"Motion Severity Sweep -- Slice {self.config.demo_slice} "
            f"(one Gaussian draw per level)",
            fontweight="bold", fontsize=14,
        )
        for ax, name in zip(axes, names):
            pose = realized_poses[name]
            color = "#88ff88" if name == "None" else "#ff8866"
            self._plotter.draw_image_panel(
                ax, corrupted_images[name],
                title=f"{name}\n{pose.rotation_deg:+.2f}°, "
                      f"({pose.translation_x_px:+.2f}, {pose.translation_y_px:+.2f}) px",
                title_color=color, fontsize=9,
            )
        output_path = f"{self.config.output_dir}/rss_motion_sweep.png"
        self._record_saved_file(self._plotter.save(fig, output_path))

    # ------------------------------------------------------------------ #
    #  Stage 4: proof that the same severity never gives the same pose twice
    # ------------------------------------------------------------------ #

    def _save_resampling_proof(self, severity_table: MotionSeverityTable) -> None:
        """Draw ``n_resampling_draws`` independent poses per severity level
        (from an RNG stream independent of the one used above) and scatter
        them, to visually demonstrate that a severity level is a
        DISTRIBUTION over plausible poses, not one fixed value.
        """
        demo_sampler = GaussianMotionSampler(
            pixel_spacing_mm=severity_table.pixel_spacing_mm,
            rng=np.random.default_rng(self.config.rng_seed + 1),
        )
        n_draws = self.config.n_resampling_draws
        levels = list(severity_table)

        fig, axes = plt.subplots(1, len(levels), figsize=(3.2 * len(levels), 3.4))
        fig.suptitle(f"{n_draws} Independent Gaussian Draws per Severity Level",
                     fontweight="bold", fontsize=13)

        for j, level in enumerate(levels):
            draws = [demo_sampler.sample(level) for _ in range(n_draws)]
            rotations = np.array([pose.rotation_deg for pose in draws])
            translation_magnitudes = np.hypot(
                np.array([pose.translation_x_px for pose in draws]),
                np.array([pose.translation_y_px for pose in draws]),
            )

            ax = axes[j]
            ax.scatter(rotations, translation_magnitudes, s=10, alpha=0.5,
                       color="#ff8866", edgecolors="none")
            ax.set_title(level.name, color="white", fontsize=10)
            ax.set_xlabel("rotation (°)", fontsize=8)
            if j == 0:
                ax.set_ylabel("|translation| (px)", fontsize=8)
            ax.tick_params(labelsize=7)

        output_path = f"{self.config.output_dir}/gaussian_resampling_demo.png"
        self._record_saved_file(self._plotter.save(fig, output_path))

    # ------------------------------------------------------------------ #
    #  Small helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _slug(name: str) -> str:
        return name.lower().replace("-", "")
