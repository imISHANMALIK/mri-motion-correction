"""
section2_percoil_kspace_motion.py
====================================

WHAT THIS PIPELINE DOES (plain-language summary)
----------------------------------------------------
Section 1 applied motion directly to the finished, coil-combined picture.
This pipeline goes one step earlier in the imaging pipeline and works on
the RAW PER-COIL K-SPACE of a single slice instead. For every receiver
coil (however many the file has -- read from the data, never hard-coded),
it:

    1. Decodes that coil's raw k-space into a complex image (inverse FFT).
    2. Rotates + shifts that image using the SAME realistic, Gaussian-
       sampled severity levels as Section 1 -- one physical head pose is
       drawn per severity and applied IDENTICALLY to every coil, because
       real rigid head motion is one physical event experienced by every
       receiver channel at once, not something each coil feels separately.
    3. Re-encodes the moved image back into k-space (forward FFT).

There is no coil combination here, no partial line-swapping, and no
quality metrics -- just the coil-image <-> k-space round trip under
motion, for every coil, at every severity. (Section 3 later checks whether
this per-coil route gives the same final picture as Section 1's much
cheaper direct-to-image shortcut.)

PIPELINE STAGES
-----------------
    1. Load one slice's raw k-space (every coil) and the scan geometry.
    2. Build the severity table (same six bands as Section 1).
    3. Decode: inverse-FFT every coil into a clean complex image.
    4. For every severity: draw one pose, move every coil, re-encode.
    5. Save an "every coil, this severity" image grid AND k-space grid,
       for every severity level.
"""

from __future__ import annotations

from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from motion_correction.config import Section2Config
from motion_correction.core.fourier import FourierTransform2D
from motion_correction.core.motion_sampler import GaussianMotionSampler, MotionPose
from motion_correction.core.motion_severity import MotionSeverityTable
from motion_correction.core.rigid_motion import RigidMotionModel
from motion_correction.io.dataset import FastMRIBrainDataset, SliceKspace
from motion_correction.pipelines.base import BasePipeline


class Section2PerCoilKspacePipeline(BasePipeline):
    """Moves every receiver coil's raw complex image by one shared,
    randomly-sampled rigid pose per severity level, and re-encodes each
    back into k-space.

    Parameters
    ----------
    config : Section2Config
        See ``config.py`` for every adjustable setting.
    """

    SECTION_TITLE = "Section 2 -- Per-Coil K-Space Round-Trip Under Motion"

    def __init__(self, config: Section2Config):
        super().__init__(config)
        self.config: Section2Config = config
        self._fourier = FourierTransform2D()
        self._rigid_motion = RigidMotionModel()

    def run(self) -> Dict[str, Any]:
        self._print_start_banner()

        dataset = FastMRIBrainDataset(self.config.paths.h5_path)
        slice_data = self._load_slice(dataset)

        severity_table = MotionSeverityTable(
            levels=self.config.severity_levels,
            pixel_spacing_mm=slice_data.geometry.pixel_spacing_mm,
        )
        print(f"   Pixel spacing (from header): {slice_data.geometry.pixel_spacing_mm:.4f} mm/px")

        clean_coil_images = self._decode_every_coil(slice_data)
        moved_images, moved_kspace, realized_poses = self._move_and_reencode_every_severity(
            clean_coil_images, severity_table, slice_data.n_coils
        )
        self._save_every_coil_grids(moved_images, moved_kspace, realized_poses, slice_data.n_coils)

        self._print_completion_banner([
            f"Slice {self.config.slice_idx} | {slice_data.n_coils} coils | "
            f"{len(severity_table)} severities (RNG seed {self.config.rng_seed}) | "
            f"{slice_data.n_coils * len(severity_table)} moved images + re-encoded k-spaces",
        ])

        return {
            "realized_poses": realized_poses,
            "moved_images": moved_images,
            "moved_kspace": moved_kspace,
        }

    # ------------------------------------------------------------------ #
    #  Stage 1: load data
    # ------------------------------------------------------------------ #

    def _load_slice(self, dataset: FastMRIBrainDataset) -> SliceKspace:
        print(f"\U0001F4C2 Loading HDF5 (slice {self.config.slice_idx} only) ...")
        slice_data = dataset.read_slice_kspace(self.config.slice_idx)
        print(f"✅ Loaded slice {self.config.slice_idx} | k-space per coil: "
              f"{slice_data.n_freq}x{slice_data.n_phase} | n_coils = {slice_data.n_coils} "
              f"(read from the data, not hard-coded)")
        return slice_data

    # ------------------------------------------------------------------ #
    #  Stage 2: decode every coil
    # ------------------------------------------------------------------ #

    def _decode_every_coil(self, slice_data: SliceKspace) -> np.ndarray:
        """Inverse-FFT every coil's raw k-space into a clean complex image.
        No cropping, no combination -- just the raw decode."""
        clean_images = np.array([
            self._fourier.to_image(slice_data.kspace[c]) for c in range(slice_data.n_coils)
        ])
        print(f"✅ Decoded {slice_data.n_coils} coil images, shape each {clean_images.shape[1:]}")
        return clean_images

    # ------------------------------------------------------------------ #
    #  Stage 3: move + re-encode every coil, for every severity
    # ------------------------------------------------------------------ #

    def _move_and_reencode_every_severity(
        self,
        clean_coil_images: np.ndarray,
        severity_table: MotionSeverityTable,
        n_coils: int,
    ):
        """For every severity level: draw ONE pose and apply it to EVERY
        coil's clean image, then FFT each moved image back to k-space.

        The pose is drawn once per severity and reused for every coil,
        because real rigid head motion is one physical pose observed
        identically by all receiver channels -- only each coil's own
        sensitivity pattern differs, exactly as on a real scan.
        """
        sampler = GaussianMotionSampler(
            pixel_spacing_mm=severity_table.pixel_spacing_mm,
            rng=np.random.default_rng(self.config.rng_seed),
        )

        moved_images: Dict[str, np.ndarray] = {}
        moved_kspace: Dict[str, np.ndarray] = {}
        realized_poses: Dict[str, MotionPose] = {}

        for level in severity_table:
            pose = sampler.sample(level)
            realized_poses[level.name] = pose

            coil_images_moved = np.array([
                self._rigid_motion.apply(clean_coil_images[c], *pose.as_tuple())
                for c in range(n_coils)
            ])
            coil_kspace_moved = np.array([
                self._fourier.to_kspace(coil_images_moved[c]) for c in range(n_coils)
            ])

            moved_images[level.name] = coil_images_moved
            moved_kspace[level.name] = coil_kspace_moved

            print(f"   {level.name:12s} -> ({pose.rotation_deg:+.2f}°, "
                  f"({pose.translation_x_px:+.2f}, {pose.translation_y_px:+.2f}) px) "
                  f"-> moved {n_coils} coil images, re-encoded {n_coils} k-spaces")

        realized_df = pd.DataFrame([
            {"name": name, **pose.__dict__} for name, pose in realized_poses.items()
        ])
        print(f"\n✅ Done: {len(severity_table)} severities x {n_coils} coils = "
              f"{len(severity_table) * n_coils} moved images and re-encoded k-spaces.")
        print("\nRealized (sampled) poses for this run:")
        print(realized_df.to_string(index=False))

        return moved_images, moved_kspace, realized_poses

    # ------------------------------------------------------------------ #
    #  Stage 4: "every coil, every pose" grids
    # ------------------------------------------------------------------ #

    def _save_every_coil_grids(
        self,
        moved_images: Dict[str, np.ndarray],
        moved_kspace: Dict[str, np.ndarray],
        realized_poses: Dict[str, MotionPose],
        n_coils: int,
    ) -> None:
        n_cols = self.config.grid_columns
        n_rows = int(np.ceil(n_coils / n_cols))

        for name, pose in realized_poses.items():
            slug = name.lower().replace("-", "")
            pose_caption = (f"({pose.rotation_deg:+.2f}°, "
                             f"({pose.translation_x_px:+.2f}, {pose.translation_y_px:+.2f}) px)")

            self._save_grid(
                images=moved_images[name], n_coils=n_coils, n_rows=n_rows, n_cols=n_cols,
                title=f"Severity '{name}' {pose_caption} -- Every Coil's Moved Image",
                output_path=f"{self.config.output_dir}/allcoils_pose_{slug}.png",
                panel_drawer=lambda ax, img, c: self._plotter.draw_image_panel(
                    ax, img, title=f"Coil {c}", title_color="#ff8866", fontsize=9
                ),
            )
            self._save_grid(
                images=moved_kspace[name], n_coils=n_coils, n_rows=n_rows, n_cols=n_cols,
                title=f"Severity '{name}' {pose_caption} -- Every Coil's Re-encoded K-Space",
                output_path=f"{self.config.output_dir}/allcoils_pose_{slug}_kspace.png",
                panel_drawer=lambda ax, img, c: self._plotter.draw_kspace_panel(
                    ax, img, title=f"Coil {c}", title_color="#88ccff", fontsize=9
                ),
            )

        print(f"\n✅ Saved {len(realized_poses)} image grids + {len(realized_poses)} k-space grids "
              f"(all {n_coils} coils x all {len(realized_poses)} severities).")

    def _save_grid(self, images, n_coils, n_rows, n_cols, title, output_path, panel_drawer) -> None:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.2 * n_rows))
        fig.suptitle(title, fontweight="bold")
        for c, ax in enumerate(np.array(axes).flat):
            if c < n_coils:
                panel_drawer(ax, images[c], c)
            else:
                ax.axis("off")
        self._record_saved_file(self._plotter.save(fig, output_path))
