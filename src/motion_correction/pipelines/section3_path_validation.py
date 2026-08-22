"""
section3_path_validation.py
==============================

WHAT THIS PIPELINE DOES (plain-language summary)
----------------------------------------------------
Sections 1 and 2 corrupt the same physical head pose two different ways:
Section 1 applies it directly to the finished RSS picture; Section 2
applies it to each raw coil image and re-encodes to k-space. This pipeline
asks the question those two leave open: ARE THOSE TWO ROUTES EQUIVALENT?

For every severity level, one realistic Gaussian-sampled pose is drawn and
pushed down two parallel paths:

    Path A ("coil-then-RSS"): move every raw coil image by that pose,
        centre-crop each to reconstruction space, then RSS-combine.
    Path B ("RSS-then-move"): move the already-combined, cropped
        ground-truth RSS image directly by the SAME pose.

If image A and image B are nearly identical, it means Section 1's much
cheaper direct-to-image shortcut is a trustworthy stand-in for Section 2's
more expensive, more physically faithful per-coil route. This pipeline
quantifies "nearly identical" with SSIM, MSE, NRMSE, and a pixel-wise
absolute error map, instead of just asserting it by eye.

PIPELINE STAGES
-----------------
    1. Load one slice's raw k-space and the scan geometry.
    2. Build the severity table.
    3. Recompute the ground-truth RSS image from raw k-space, and validate
       it against the file's own ``reconstruction_rss``.
    4. For every severity: one shared pose, both paths, full metrics.
    5. Save a summary plot of every metric across all severities.
"""

from __future__ import annotations

from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from motion_correction.config import Section3Config
from motion_correction.core.coil_combination import CoilCombiner
from motion_correction.core.cropping import CenterCropper
from motion_correction.core.ground_truth import GroundTruthReconstructor
from motion_correction.core.metrics import ImageComparisonResult, ImageQualityComparator
from motion_correction.core.motion_sampler import GaussianMotionSampler, MotionPose
from motion_correction.core.motion_severity import MotionSeverityTable
from motion_correction.core.rigid_motion import RigidMotionModel
from motion_correction.io.dataset import FastMRIBrainDataset, SliceKspace
from motion_correction.pipelines.base import BasePipeline


class Section3PathValidationPipeline(BasePipeline):
    """Validates that moving every coil then RSS-combining ("Path A") gives
    (almost) the same corrupted image as moving the already-combined RSS
    image directly ("Path B"), across every severity level.

    Parameters
    ----------
    config : Section3Config
    """

    SECTION_TITLE = "Section 3 -- Coil-wise Motion vs. Direct RSS Motion (Path A vs Path B)"

    def __init__(self, config: Section3Config):
        super().__init__(config)
        self.config: Section3Config = config
        self._cropper = CenterCropper()
        self._combiner = CoilCombiner()
        self._rigid_motion = RigidMotionModel()
        self._comparator = ImageQualityComparator()
        self._ground_truth_reconstructor = GroundTruthReconstructor()

    def run(self) -> Dict[str, Any]:
        self._print_start_banner()

        dataset = FastMRIBrainDataset(self.config.paths.h5_path)
        slice_data = self._load_slice(dataset)
        file_rss_slice = dataset.read_rss_slice(self.config.slice_idx)

        severity_table = MotionSeverityTable(
            levels=self.config.severity_levels,
            pixel_spacing_mm=slice_data.geometry.pixel_spacing_mm,
        )

        clean_coils_full, ground_truth_rss = self._build_and_validate_ground_truth(
            slice_data, file_rss_slice
        )
        white_point = self._plotter.display.white_point(ground_truth_rss)  # shared scale for every comparison

        metrics_df, image_a_by_level, image_b_by_level = self._compare_paths_at_every_severity(
            clean_coils_full, ground_truth_rss, severity_table, white_point
        )
        self._save_metrics_summary_plot(metrics_df)

        self._print_completion_banner([
            f"Slice {self.config.slice_idx} | {slice_data.n_coils} coils | "
            f"{len(severity_table)} severities (RNG seed {self.config.rng_seed})",
            f"Worst-case SSIM across severities : {metrics_df['ssim'].min():.5f}",
            f"Worst-case NRMSE across severities: {metrics_df['nrmse'].max():.2e}",
        ])

        return {
            "metrics": metrics_df,
            "image_a_by_level": image_a_by_level,
            "image_b_by_level": image_b_by_level,
        }

    # ------------------------------------------------------------------ #
    #  Stage 1: load data
    # ------------------------------------------------------------------ #

    def _load_slice(self, dataset: FastMRIBrainDataset) -> SliceKspace:
        print(f"\U0001F4C2 Loading HDF5 (slice {self.config.slice_idx} only) ...")
        slice_data = dataset.read_slice_kspace(self.config.slice_idx)
        print(f"✅ Loaded slice {self.config.slice_idx} | k-space per coil: "
              f"{slice_data.n_freq}x{slice_data.n_phase} | n_coils = {slice_data.n_coils}")
        print(f"   Pixel spacing: {slice_data.geometry.pixel_spacing_mm:.4f} mm/px | "
              f"recon shape: {slice_data.geometry.recon_matrix_shape}")
        return slice_data

    # ------------------------------------------------------------------ #
    #  Stage 2: ground truth + validation against the file's own RSS
    # ------------------------------------------------------------------ #

    def _build_and_validate_ground_truth(self, slice_data: SliceKspace, file_rss_slice: np.ndarray):
        """Manually recompute the RSS image from raw k-space (decode every
        coil, centre-crop to reconstruction space, RSS-combine), then
        validate it against the file's own ``reconstruction_rss`` before
        trusting it as ground truth for the rest of this pipeline.

        Both Path A and Path B must start from the SAME clean coil images
        for the comparison between them to mean anything -- this is why
        the ground truth is recomputed manually (via the shared
        ``GroundTruthReconstructor``, also used by Section 4) rather than
        simply trusted as given.
        """
        result = self._ground_truth_reconstructor.reconstruct_and_validate(
            slice_kspace=slice_data,
            file_rss_slice=file_rss_slice,
            tolerance=self.config.rss_validation_tolerance,
        )

        print(f"✅ Decoded {slice_data.n_coils} coil images, full FOV "
              f"{result.clean_coils_full.shape[1:]} -> cropped {result.rss_image.shape}")
        print(f"   Manual RSS vs. file's reconstruction_rss: relative error = "
              f"{result.relative_error:.2e} (after matching global scale factor "
              f"{result.scale_factor:.3f})")
        print("   -> Manual pipeline validated: proceeding with this RSS image as ground truth.")

        return result.clean_coils_full, result.rss_image

    # ------------------------------------------------------------------ #
    #  Stage 3: Path A vs Path B, every severity
    # ------------------------------------------------------------------ #

    def _compare_paths_at_every_severity(
        self,
        clean_coils_full: np.ndarray,
        ground_truth_rss: np.ndarray,
        severity_table: MotionSeverityTable,
        white_point: float,
    ):
        n_coils = clean_coils_full.shape[0]
        recon_shape = ground_truth_rss.shape

        sampler = GaussianMotionSampler(
            pixel_spacing_mm=severity_table.pixel_spacing_mm,
            rng=np.random.default_rng(self.config.rng_seed),
        )

        rows: List[dict] = []
        image_a_by_level: Dict[str, np.ndarray] = {}
        image_b_by_level: Dict[str, np.ndarray] = {}

        for level in severity_table:
            pose = sampler.sample(level)

            # --- Path A: move every full-FOV coil image, crop, RSS-combine ---
            coils_moved_full = np.array([
                self._rigid_motion.apply(clean_coils_full[c], *pose.as_tuple())
                for c in range(n_coils)
            ])
            coils_moved_crop = self._cropper.crop(coils_moved_full, recon_shape)
            image_a = self._combiner.root_sum_of_squares(coils_moved_crop)

            # --- Path B: move the already-combined, cropped RSS image directly ---
            image_b = self._rigid_motion.apply(ground_truth_rss, *pose.as_tuple())

            metrics, error_map = self._comparator.compare(image_a, image_b, vmax=white_point)

            image_a_by_level[level.name] = image_a
            image_b_by_level[level.name] = image_b
            rows.append({
                "name": level.name, **pose.__dict__, **metrics.as_dict(),
            })

            self._save_path_comparison_figure(
                level.name, pose, ground_truth_rss, image_a, image_b, error_map, metrics, white_point
            )

        metrics_df = pd.DataFrame(rows)[[
            "name", "rotation_deg", "translation_x_px", "translation_y_px",
            "ssim", "mse", "nrmse", "max_abs_err", "mean_abs_err",
        ]]
        return metrics_df, image_a_by_level, image_b_by_level

    def _save_path_comparison_figure(
        self,
        level_name: str,
        pose: MotionPose,
        ground_truth_rss: np.ndarray,
        image_a: np.ndarray,
        image_b: np.ndarray,
        error_map: np.ndarray,
        metrics: ImageComparisonResult,
        white_point: float,
    ) -> None:
        slug = level_name.lower().replace("-", "")
        fig, axes = plt.subplots(1, 4, figsize=(16.4, 4.4))
        fig.suptitle(
            f"Severity '{level_name}' ({pose.rotation_deg:+.2f}°, "
            f"({pose.translation_x_px:+.2f}, {pose.translation_y_px:+.2f}) px) -- "
            f"SSIM={metrics.ssim:.5f}  MSE={metrics.mse:.2e}  NRMSE={metrics.nrmse:.2e}",
            fontweight="bold", fontsize=11,
        )
        self._plotter.draw_image_panel(axes[0], ground_truth_rss, "Ground truth (no motion)",
                                        title_color="#cccccc", vmax=white_point)
        self._plotter.draw_image_panel(axes[1], image_a, "A: coil-then-RSS",
                                        title_color="#ff8866", vmax=white_point)
        self._plotter.draw_image_panel(axes[2], image_b, "B: RSS-then-move",
                                        title_color="#88ccff", vmax=white_point)
        self._plotter.draw_error_map_panel(axes[3], error_map, "|A - B| pixel-wise error", fig=fig)

        output_path = f"{self.config.output_dir}/pathA_vs_pathB_{slug}.png"
        self._record_saved_file(self._plotter.save(fig, output_path))

    # ------------------------------------------------------------------ #
    #  Stage 4: metrics-vs-severity summary
    # ------------------------------------------------------------------ #

    def _save_metrics_summary_plot(self, metrics_df: pd.DataFrame) -> None:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        x = np.arange(len(metrics_df))
        labels = metrics_df["name"]

        axes[0].plot(x, metrics_df["ssim"], "o-", color="#88ff88")
        axes[0].set_title("SSIM (A vs B)", color="white", fontsize=11)
        axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        axes[0].set_ylim(min(0.98, metrics_df["ssim"].min() - 0.01), 1.001)

        axes[1].plot(x, metrics_df["nrmse"], "o-", color="#ff8866")
        axes[1].set_title("NRMSE (A vs B)", color="white", fontsize=11)
        axes[1].set_xticks(x); axes[1].set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        axes[1].set_yscale("log")

        axes[2].plot(x, metrics_df["mean_abs_err"], "o-", color="#88ccff", label="mean |err|")
        axes[2].plot(x, metrics_df["max_abs_err"], "s--", color="#ffcc66", label="max |err|")
        axes[2].set_title("Pixel-wise Absolute Error (A vs B)", color="white", fontsize=11)
        axes[2].set_xticks(x); axes[2].set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        axes[2].set_yscale("log")
        axes[2].legend(fontsize=8)

        for ax in axes:
            ax.tick_params(labelsize=8)

        output_path = f"{self.config.output_dir}/metrics_vs_severity.png"
        self._record_saved_file(self._plotter.save(fig, output_path))

        print("\nFull metrics table:")
        print(metrics_df.to_string(index=False))
