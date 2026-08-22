"""
section4_interleaved_motion.py
=================================

WHAT THIS PIPELINE DOES (plain-language summary)
----------------------------------------------------
Sections 1-3 all corrupt a slice with ONE motion pose held for the entire
acquisition. Real motion during a scan is rarely that clean: the head can
hold a handful of DIFFERENT poses across the readout, with different
k-space lines collected under each one. This pipeline builds that scenario:

    1. A LINE-ASSIGNMENT MATRIX. The slice's phase-encode lines are split,
       round-robin, into ``n_states`` interleaved groups (state 0 owns
       lines 0, 4, 8, ...; state 1 owns 1, 5, 9, ...; etc for the default
       4-state, stride-4 case) -- mimicking a multi-shot interleaved
       acquisition where each shot collects every Nth line while the head
       holds one pose.
    2. ONE RIGID POSE PER STATE, built as a small random walk starting
       from perfect stillness (see ``core/motion_trajectory.py``).
    3. THREE VIEWS of the same poses, laid out as a 3-row table:
         - Row 1: each pose applied directly to the finished ground-truth
           image (no coils, no k-space) -- "what does this pose alone do".
         - Row 2: each pose applied to every coil, re-encoded, and then
           ONLY that state's own lines are spliced into the otherwise
           clean, fully-sampled k-space -- isolating that state's motion
           against a clean backdrop, with no undersampling aliasing mixed
           in.
         - Row 3: the acquisition-realistic version -- each pose applied
           to every coil, re-encoded, and then ONLY that state's own lines
           are kept (everything else zeroed). The final combined image
           sums all states' (disjoint) k-spaces before one shared decode,
           which is exactly equivalent to splicing every state's lines
           into one shared k-space matrix.

A "zero-motion reference" version of the same three-row table (every state
pinned to exactly zero motion) is also produced, to confirm all three
routes collapse back to the untouched ground truth when there is nothing
to reconstruct away from.

PIPELINE STAGES
-----------------
    1.  Load one slice's raw k-space and validate its line count.
    2.  Build and validate the interleaved line-assignment matrix.
    3.  Generate the random-walk motion trajectory (one pose per state).
    4.  Recompute and validate the ground-truth RSS image.
    5.  Build Row 1 (direct-to-image motion).
    6.  Build Row 2 (per-coil motion, isolated via k-space splice).
    7.  Build Row 3 (per-state k-space splice + the final composite).
    8.  Save the final-composite-vs-ground-truth figure and the
        representative-coil k-space splice figure.
    9.  Save the full 3-row summary table.
    10. Repeat steps 3-9 with every pose pinned to zero motion, as a
        sanity-check reference.
    11. Save six "deep dive" folders (one per table row, real + zero
        motion) with a final-vs-ground-truth panel, a spectrum comparison,
        and the line-assignment figure.
"""

from __future__ import annotations

import os
import shutil
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from motion_correction.config import Section4Config
from motion_correction.core.coil_combination import CoilCombiner
from motion_correction.core.cropping import CenterCropper
from motion_correction.core.fourier import FourierTransform2D
from motion_correction.core.ground_truth import GroundTruthReconstructor, GroundTruthResult
from motion_correction.core.kspace_line_splice import KspaceLineSplicer
from motion_correction.core.line_assignment import InterleavedLineAssignment
from motion_correction.core.metrics import ImageQualityComparator
from motion_correction.core.motion_sampler import MotionPose
from motion_correction.core.motion_trajectory import RandomWalkMotionTrajectory
from motion_correction.core.rigid_motion import RigidMotionModel
from motion_correction.io.dataset import FastMRIBrainDataset, SliceKspace
from motion_correction.pipelines.base import BasePipeline


class Section4InterleavedMotionPipeline(BasePipeline):
    """Simulates a multi-state interleaved acquisition, where the head
    holds a different rigid pose while each group of k-space lines is
    collected, and compares three ways of visualizing/reconstructing that
    scenario.

    Parameters
    ----------
    config : Section4Config
    """

    SECTION_TITLE = "Section 4 -- 4-State Interleaved Motion During Acquisition"

    #: The five deep-dive folders built from the generic
    #: (final image, ground truth) comparison. "fourstate_table_row3" is
    #: deliberately excluded -- it is built directly from Section 9b/9c's
    #: real per-coil k-space splice, not from this generic recipe.
    _GENERIC_DEEP_DIVE_FOLDERS = (
        ("fourstate_table_row1", "Row 1"),
        ("fourstate_table_row2", "Row 2"),
        ("fourstate_zero_motion_reference_row1", "Row 1 (zero motion)"),
        ("fourstate_zero_motion_reference_row2", "Row 2 (zero motion)"),
        ("fourstate_zero_motion_reference_row3", "Row 3 (zero motion)"),
    )

    def __init__(self, config: Section4Config):
        super().__init__(config)
        self.config: Section4Config = config
        self._fourier = FourierTransform2D()
        self._cropper = CenterCropper()
        self._combiner = CoilCombiner()
        self._rigid_motion = RigidMotionModel()
        self._comparator = ImageQualityComparator()
        self._splicer = KspaceLineSplicer()
        self._ground_truth_reconstructor = GroundTruthReconstructor()

    def run(self) -> Dict[str, Any]:
        self._print_start_banner()

        dataset = FastMRIBrainDataset(self.config.paths.h5_path)
        slice_data, file_rss_slice = self._load_slice(dataset)

        line_assignment = self._build_line_assignment(slice_data.n_phase)
        motion_poses = self._generate_motion_trajectory()

        ground_truth = self._build_ground_truth(slice_data, file_rss_slice)
        white_point = self._plotter.display.white_point(ground_truth.rss_image)
        recon_shape = ground_truth.rss_image.shape

        # --- Real-trajectory table (Rows 1-3) ---
        row1_images = self._build_row1(ground_truth.rss_image, motion_poses)
        row2_images = self._build_row2(
            ground_truth.clean_coils_full, slice_data.kspace, motion_poses, line_assignment, recon_shape
        )
        row3_images, final_image, final_kspace = self._build_row3_and_composite(
            ground_truth.clean_coils_full, motion_poses, line_assignment, recon_shape
        )

        row3_dir = f"{self.config.output_dir}/fourstate_table_row3"
        final_ssim, final_nrmse = self._save_final_vs_ground_truth_panel(
            ground_truth.rss_image, final_image, white_point,
            output_path=f"{row3_dir}/final_vs_groundtruth.png", row_label="Row 3",
        )
        self._save_kspace_line_splice_figure(
            clean_kspace_coil=slice_data.kspace[self.config.display_coil_idx],
            final_kspace_coil=final_kspace[self.config.display_coil_idx],
            coil_idx=self.config.display_coil_idx,
            output_dir=row3_dir,
        )
        self._save_full_table(
            ground_truth.rss_image, row1_images, row2_images, row3_images, final_image, white_point
        )

        # --- Zero-motion reference table (same three rows, sanity check) ---
        zero_poses = RandomWalkMotionTrajectory.zero_motion_reference(self.config.n_states)
        row1_images_zero = self._build_row1(ground_truth.rss_image, zero_poses)
        row2_images_zero = self._build_row2(
            ground_truth.clean_coils_full, slice_data.kspace, zero_poses, line_assignment, recon_shape
        )
        row3_images_zero, final_image_zero, _ = self._build_row3_and_composite(
            ground_truth.clean_coils_full, zero_poses, line_assignment, recon_shape
        )
        self._save_zero_motion_reference_table(
            ground_truth.rss_image, row1_images_zero, row2_images_zero, row3_images_zero,
            final_image_zero, white_point,
        )

        # --- Six per-row deep-dive folders ---
        row1_combined = self._root_mean_of_squares(row1_images)
        row1_combined_zero = self._root_mean_of_squares(row1_images_zero)
        deep_dive_sources = {
            "fourstate_table_row1": row1_combined,
            "fourstate_table_row2": final_image,
            "fourstate_zero_motion_reference_row1": row1_combined_zero,
            "fourstate_zero_motion_reference_row2": final_image_zero,
            "fourstate_zero_motion_reference_row3": final_image_zero,
        }
        for folder_name, row_label in self._GENERIC_DEEP_DIVE_FOLDERS:
            self._save_deep_dive_folder(
                folder_name, row_label, deep_dive_sources[folder_name], ground_truth.rss_image, white_point
            )

        all_folders = ["fourstate_table_row1", "fourstate_table_row2", "fourstate_table_row3",
                       "fourstate_zero_motion_reference_row1", "fourstate_zero_motion_reference_row2",
                       "fourstate_zero_motion_reference_row3"]
        self._save_line_assignment_into_all_folders(line_assignment, all_folders)

        self._print_completion_banner([
            f"Slice {self.config.slice_idx} | {slice_data.n_coils} coils | "
            f"{self.config.n_states} motion states (interleaved stride {self.config.line_stride}, "
            f"trajectory seed {self.config.trajectory_seed})",
            f"Final composite vs. ground truth: SSIM = {final_ssim:.4f}  NRMSE = {final_nrmse:.4f}",
        ])

        return {
            "motion_poses": motion_poses,
            "final_image": final_image,
            "final_ssim": final_ssim,
            "final_nrmse": final_nrmse,
        }

    # ------------------------------------------------------------------ #
    #  Stage 1: load data
    # ------------------------------------------------------------------ #

    def _load_slice(self, dataset: FastMRIBrainDataset) -> Tuple[SliceKspace, np.ndarray]:
        print(f"\U0001F4C2 Loading HDF5 (slice {self.config.slice_idx} only) ...")
        slice_data = dataset.read_slice_kspace(self.config.slice_idx)
        file_rss_slice = dataset.read_rss_slice(self.config.slice_idx)

        print(f"✅ Loaded slice {self.config.slice_idx} | k-space per coil: "
              f"{slice_data.n_freq}x{slice_data.n_phase} | n_coils = {slice_data.n_coils}")
        print(f"   Pixel spacing: {slice_data.geometry.pixel_spacing_mm:.4f} mm/px | "
              f"recon shape: {slice_data.geometry.recon_matrix_shape}")

        if self.config.expected_n_phase is not None and slice_data.n_phase != self.config.expected_n_phase:
            raise ValueError(
                f"This pipeline's line-assignment matrix is written for "
                f"{self.config.expected_n_phase} phase-encode lines; this slice has "
                f"{slice_data.n_phase}."
            )
        return slice_data, file_rss_slice

    # ------------------------------------------------------------------ #
    #  Stage 2: line assignment
    # ------------------------------------------------------------------ #

    def _build_line_assignment(self, n_phase: int) -> InterleavedLineAssignment:
        line_assignment = InterleavedLineAssignment(
            n_states=self.config.n_states, n_phase=n_phase, stride=self.config.line_stride
        )
        line_assignment.validate_exact_partition()

        one_indexed = line_assignment.one_indexed_columns()
        print(f"Line-assignment matrix: {one_indexed.shape[0]} states x {one_indexed.shape[1]} lines each")
        for state_idx, row in enumerate(one_indexed):
            print(f"  T{state_idx + 1}: {row[0]}, {row[1]}, {row[2]}, {row[3]}, ..., "
                  f"{row[-2]}, {row[-1]}  ({len(row)} lines)")
        print("✅ Confirmed: the states exactly partition all phase-encode lines -- no gaps, no overlap.")
        return line_assignment

    # ------------------------------------------------------------------ #
    #  Stage 3: motion trajectory
    # ------------------------------------------------------------------ #

    def _generate_motion_trajectory(self) -> List[MotionPose]:
        trajectory_generator = RandomWalkMotionTrajectory(
            rotation_step_sigma_deg=self.config.rot_step_sigma_deg,
            translation_step_sigma_px=self.config.trans_step_sigma_px,
            seed=self.config.trajectory_seed,
        )
        poses = trajectory_generator.generate(self.config.n_states)

        trajectory_df = pd.DataFrame([
            {"state": f"T{s + 1}", **pose.__dict__} for s, pose in enumerate(poses)
        ])
        print("\nMotion trajectory (one pose per state):")
        print(trajectory_df.to_string(index=False))
        return poses

    # ------------------------------------------------------------------ #
    #  Stage 4: ground truth
    # ------------------------------------------------------------------ #

    def _build_ground_truth(self, slice_data: SliceKspace, file_rss_slice: np.ndarray) -> GroundTruthResult:
        result = self._ground_truth_reconstructor.reconstruct_and_validate(
            slice_kspace=slice_data, file_rss_slice=file_rss_slice,
            tolerance=self.config.rss_validation_tolerance,
        )
        print(f"✅ Decoded {slice_data.n_coils} coil images, full FOV "
              f"{result.clean_coils_full.shape[1:]} -> cropped {result.rss_image.shape}")
        print(f"   Manual RSS vs. file's reconstruction_rss: relative error = "
              f"{result.relative_error:.2e} (after matching global scale factor "
              f"{result.scale_factor:.3f})")
        print("   -> Manual pipeline validated: proceeding with this RSS image as ground truth.")
        return result

    # ------------------------------------------------------------------ #
    #  Shared per-coil "move + re-encode" + "decode + crop + RSS" helpers
    # ------------------------------------------------------------------ #

    def _move_and_reencode_all_coils(self, clean_coils_full: np.ndarray, pose: MotionPose) -> np.ndarray:
        """Apply ONE pose to every coil's clean image and re-encode each
        back into k-space -- the one physical event ("the head moved to
        this pose") observed identically by every receiver channel."""
        n_coils = clean_coils_full.shape[0]
        moved_kspace = np.empty_like(clean_coils_full)
        for c in range(n_coils):
            moved_image = self._rigid_motion.apply(clean_coils_full[c], *pose.as_tuple())
            moved_kspace[c] = self._fourier.to_kspace(moved_image)
        return moved_kspace

    def _decode_crop_combine(self, kspace_stack: np.ndarray, recon_shape) -> np.ndarray:
        """Inverse-FFT every coil, centre-crop to reconstruction space, and
        RSS-combine -- the standard "k-space back to a picture" recipe
        reused for every row of this pipeline's table."""
        n_coils = kspace_stack.shape[0]
        images_full = np.array([self._fourier.to_image(kspace_stack[c]) for c in range(n_coils)])
        images_crop = self._cropper.crop(images_full, recon_shape)
        return self._combiner.root_sum_of_squares(images_crop)

    @staticmethod
    def _root_mean_of_squares(images: List[np.ndarray]) -> np.ndarray:
        """Combine several full reconstructions of the SAME underlying
        picture (each under a different pose) with a root-MEAN-of-squares,
        rather than a root-SUM-of-squares: a plain sum would double-count
        the coherent signal shared across every state and inflate
        brightness relative to the ground truth."""
        return np.sqrt(np.mean(np.array(images) ** 2, axis=0))

    # ------------------------------------------------------------------ #
    #  Row 1: motion applied directly to the combined image
    # ------------------------------------------------------------------ #

    def _build_row1(self, ground_truth_rss: np.ndarray, poses: List[MotionPose]) -> List[np.ndarray]:
        """Each pose applied on its own, straight to the finished
        ground-truth picture -- no coils, no k-space (Section 1's recipe).
        This is the cheapest, least physically realistic route; it exists
        as the baseline the other two rows are compared against."""
        images = [self._rigid_motion.apply(ground_truth_rss, *pose.as_tuple()) for pose in poses]
        print(f"✅ Row 1: {len(images)} per-state images built (direct-to-image motion)")
        return images

    # ------------------------------------------------------------------ #
    #  Row 2: motion applied per-coil, isolated via k-space line splice
    # ------------------------------------------------------------------ #

    def _build_row2(
        self,
        clean_coils_full: np.ndarray,
        base_kspace: np.ndarray,
        poses: List[MotionPose],
        line_assignment: InterleavedLineAssignment,
        recon_shape,
    ) -> List[np.ndarray]:
        """Each pose applied to every coil, re-encoded, then ONLY that
        state's own lines are spliced into the otherwise clean,
        fully-sampled k-space -- isolating what that state's motion ALONE
        contributes, against an otherwise-clean backdrop, with no
        unrelated undersampling aliasing mixed in."""
        columns_by_state = line_assignment.zero_indexed_columns()
        images = []
        for state_idx, pose in enumerate(poses):
            moved_kspace = self._move_and_reencode_all_coils(clean_coils_full, pose)
            isolated_kspace = self._splicer.replace_columns(
                base_kspace, moved_kspace, columns_by_state[state_idx]
            )
            images.append(self._decode_crop_combine(isolated_kspace, recon_shape))
        print(f"✅ Row 2: {len(images)} per-state images built "
              f"(each isolated via its own spliced lines)")
        return images

    # ------------------------------------------------------------------ #
    #  Row 3: motion-during-acquisition -- per-state splice + composite
    # ------------------------------------------------------------------ #

    def _build_row3_and_composite(
        self,
        clean_coils_full: np.ndarray,
        poses: List[MotionPose],
        line_assignment: InterleavedLineAssignment,
        recon_shape,
    ) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
        """For every state: move all coils by that state's pose, re-encode,
        then zero out every column except that state's own lines. What is
        left, decoded, is a heavily-aliased view of what that state
        contributes on its own (3 of every 4 lines are missing, for the
        default 4-state case).

        The FINAL COMPOSITE sums all states' k-spaces together. Because
        each state's k-space is zero outside its own (disjoint) lines by
        construction, summing all of them is mathematically IDENTICAL to
        splicing every state's lines into one shared k-space matrix --
        there is no overlap to resolve. This is deliberately NOT done by
        RSS-combining the per-state images above: RSS is nonlinear, and
        each per-state image is itself an aliased reconstruction from only
        a fraction of the lines, so RSS-ing them would not reconstruct the
        same picture a fully-sampled acquisition would. Summing in
        k-space, before the one shared decode, is the only combination
        that is mathematically correct here.
        """
        columns_by_state = line_assignment.zero_indexed_columns()
        state_kspaces = []
        state_images = []

        for state_idx, pose in enumerate(poses):
            moved_kspace = self._move_and_reencode_all_coils(clean_coils_full, pose)
            state_kspace = self._splicer.zero_outside_columns(moved_kspace, columns_by_state[state_idx])
            state_kspaces.append(state_kspace)
            state_images.append(self._decode_crop_combine(state_kspace, recon_shape))
            print(f"  T{state_idx + 1}: re-encoded {clean_coils_full.shape[0]} coils, "
                  f"kept {len(columns_by_state[state_idx])}/{line_assignment.n_phase} lines")

        final_kspace = np.sum(state_kspaces, axis=0)
        final_image = self._decode_crop_combine(final_kspace, recon_shape)

        print(f"✅ Row 3: final composite + {len(state_images)} per-state views built")
        return state_images, final_image, final_kspace

    # ------------------------------------------------------------------ #
    #  Final-composite-vs-ground-truth panel (used directly for Row 3,
    #  and reused by every generic deep-dive folder)
    # ------------------------------------------------------------------ #

    def _save_final_vs_ground_truth_panel(
        self,
        ground_truth_rss: np.ndarray,
        final_image: np.ndarray,
        white_point: float,
        output_path: str,
        row_label: str,
    ) -> Tuple[float, float]:
        normalized_gt = self._plotter.display.normalize(ground_truth_rss, vmax=white_point)
        normalized_final = self._plotter.display.normalize(final_image, vmax=white_point)
        error_map = np.abs(normalized_gt - normalized_final)
        ssim_value, nrmse_value = self._comparator.compare_normalized(normalized_gt, normalized_final)

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4))
        fig.suptitle(
            f"{row_label} final composite vs. ground truth -- "
            f"SSIM={ssim_value:.4f}  NRMSE={nrmse_value:.4f}",
            fontweight="bold", fontsize=11,
        )
        axes[0].imshow(normalized_gt, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("Ground truth", color="#cccccc", fontsize=10)
        axes[0].axis("off")
        axes[1].imshow(normalized_final, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title(f"{row_label} final composite", color="#88ccff", fontsize=10)
        axes[1].axis("off")
        self._plotter.draw_error_map_panel(
            axes[2], error_map, f"|ground truth - {row_label.lower()} final| error", fig=fig
        )

        self._record_saved_file(self._plotter.save(fig, output_path))
        return ssim_value, nrmse_value

    # ------------------------------------------------------------------ #
    #  Representative-coil k-space splice figure (Row 3 only)
    # ------------------------------------------------------------------ #

    def _save_kspace_line_splice_figure(
        self,
        clean_kspace_coil: np.ndarray,
        final_kspace_coil: np.ndarray,
        coil_idx: int,
        output_dir: str,
    ) -> None:
        """What "replace each state's lines into the original matrix"
        actually looks like directly in k-space, for one representative
        coil: the clean, fully-sampled k-space; the final spliced k-space
        (each group of lines came from a differently-posed re-encoding);
        and where the two differ."""
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.6))
        self._plotter.draw_kspace_panel(axes[0], clean_kspace_coil, f"Clean k-space (coil {coil_idx})")
        self._plotter.draw_kspace_panel(axes[1], final_kspace_coil, f"Final spliced k-space (coil {coil_idx})")

        log_diff = np.abs(
            FourierTransform2D.log_magnitude(final_kspace_coil)
            - FourierTransform2D.log_magnitude(clean_kspace_coil)
        )
        self._plotter.draw_error_map_panel(
            axes[2], log_diff, "|log-magnitude difference|", fig=fig, title_color="white", cmap="viridis"
        )

        self._record_saved_file(self._plotter.save(fig, f"{output_dir}/kspace_splice.png"))

    # ------------------------------------------------------------------ #
    #  Generic spectrum-comparison figure (used by the 5 other deep dives)
    # ------------------------------------------------------------------ #

    def _save_spectrum_comparison_figure(
        self, ground_truth_rss: np.ndarray, final_image: np.ndarray, row_label: str, output_dir: str
    ) -> None:
        log_gt = FourierTransform2D.log_magnitude(self._fourier.to_kspace(ground_truth_rss))
        log_final = FourierTransform2D.log_magnitude(self._fourier.to_kspace(final_image))
        log_diff = np.abs(log_final - log_gt)

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.6))
        axes[0].imshow(log_gt, cmap="inferno", aspect="auto")
        axes[0].set_title("Ground truth spectrum", color="white", fontsize=10)
        axes[0].axis("off")
        axes[1].imshow(log_final, cmap="inferno", aspect="auto")
        axes[1].set_title(f"{row_label} final spectrum", color="white", fontsize=10)
        axes[1].axis("off")
        self._plotter.draw_error_map_panel(
            axes[2], log_diff, "|log-magnitude difference|", fig=fig, title_color="white", cmap="viridis"
        )

        self._record_saved_file(self._plotter.save(fig, f"{output_dir}/kspace_splice.png"))

    def _save_deep_dive_folder(
        self, folder_name: str, row_label: str, final_image: np.ndarray,
        ground_truth_rss: np.ndarray, white_point: float,
    ) -> None:
        output_dir = f"{self.config.output_dir}/{folder_name}"
        self._save_final_vs_ground_truth_panel(
            ground_truth_rss, final_image, white_point,
            output_path=f"{output_dir}/final_vs_groundtruth.png", row_label=row_label,
        )
        self._save_spectrum_comparison_figure(ground_truth_rss, final_image, row_label, output_dir)

    # ------------------------------------------------------------------ #
    #  The full 3-row summary table
    # ------------------------------------------------------------------ #

    def _save_full_table(
        self,
        ground_truth_rss: np.ndarray,
        row1_images: List[np.ndarray],
        row2_images: List[np.ndarray],
        row3_images: List[np.ndarray],
        final_image: np.ndarray,
        white_point: float,
    ) -> None:
        n_states = self.config.n_states

        # Row 1's states are the same underlying picture under different
        # poses, so root-MEAN-of-squares avoids double-counting coherent
        # signal. Rows 2 & 3's states each carry motion on disjoint lines
        # only, so their correct "Combined" column is the k-space-domain
        # composite (final_image), not any RSS of the per-state images --
        # RSS is nonlinear and would not recover the true composite here.
        row1_combined = self._root_mean_of_squares(row1_images)

        rows_display = [
            [ground_truth_rss] + row1_images + [row1_combined],
            [ground_truth_rss] + row2_images + [final_image],
            [ground_truth_rss] + row3_images + [final_image],
        ]
        row_labels = ["Row 1\ndirect-to-image motion", "Row 2\nper-coil motion + RSS",
                      "Row 3\nk-space line splice"]
        col_labels = ["Ground truth"] + [f"T{s + 1}" for s in range(n_states)] + ["Combined (T1-Tn)"]

        fig, axes = plt.subplots(3, n_states + 2, figsize=(3.2 * (n_states + 2), 3.5 * 3))
        for i, images in enumerate(rows_display):
            for j, image in enumerate(images):
                self._plotter.draw_image_panel(axes[i, j], image, title=col_labels[j], vmax=white_point)

        fig.suptitle(f"4-State Interleaved Motion -- Slice {self.config.slice_idx}",
                     fontsize=13, fontweight="bold")
        fig.tight_layout()
        for i, label in enumerate(row_labels):
            position = axes[i, 0].get_position()
            fig.text(position.x0 - 0.025, (position.y0 + position.y1) / 2, label,
                      color="white", fontsize=9, ha="right", va="center", rotation=90)

        self._record_saved_file(self._plotter.save(fig, f"{self.config.output_dir}/fourstate_table.png"))

    # ------------------------------------------------------------------ #
    #  Zero-motion reference table
    # ------------------------------------------------------------------ #

    def _save_zero_motion_reference_table(
        self,
        ground_truth_rss: np.ndarray,
        row1_images_zero: List[np.ndarray],
        row2_images_zero: List[np.ndarray],
        row3_images_zero: List[np.ndarray],
        final_image_zero: np.ndarray,
        white_point: float,
    ) -> None:
        """The same three routes as the main table, but with every state's
        pose pinned to EXACTLY zero motion, so the untouched ground truth
        is the only thing every panel can possibly match. Row 3's
        per-state panels still show interleaved-acquisition aliasing
        (a function of undersampling, not of motion) -- the per-panel
        SSIM/NRMSE quantify that residual aliasing floor in isolation.
        """
        n_states = self.config.n_states
        row1_combined_zero = self._root_mean_of_squares(row1_images_zero)

        route_rows = [
            ("Row 1\ndirect-to-image", row1_images_zero + [row1_combined_zero]),
            ("Row 2\nper-coil isolated splice", row2_images_zero + [final_image_zero]),
            ("Row 3\nper-coil aliased splice", row3_images_zero + [final_image_zero]),
        ]
        col_labels = [f"T{s + 1}" for s in range(n_states)] + ["Combined (T1-Tn)"]
        normalized_gt = self._plotter.display.normalize(ground_truth_rss, vmax=white_point)

        fig, axes = plt.subplots(len(route_rows), n_states + 2,
                                  figsize=(3.2 * (n_states + 2), 3.7 * len(route_rows)))

        for i, (_, state_images) in enumerate(route_rows):
            self._plotter.draw_image_panel(
                axes[i, 0], ground_truth_rss, "Ground truth\n(zero motion)", vmax=white_point, fontsize=9
            )
            for j, image in enumerate(state_images):
                normalized_image = self._plotter.display.normalize(image, vmax=white_point)
                ssim_value, nrmse_value = self._comparator.compare_normalized(normalized_gt, normalized_image)
                self._plotter.draw_image_panel(
                    axes[i, j + 1], image,
                    title=f"{col_labels[j]}\nSSIM={ssim_value:.3f}  NRMSE={nrmse_value:.3f}",
                    title_color="#88ccff", vmax=white_point, fontsize=8.5,
                )

        fig.suptitle(f"Zero-Motion Reference -- Every State, All Three Routes -- "
                     f"Slice {self.config.slice_idx}", fontsize=13, fontweight="bold")
        fig.tight_layout()
        for i, (route_name, _) in enumerate(route_rows):
            position = axes[i, 0].get_position()
            fig.text(position.x0 - 0.025, (position.y0 + position.y1) / 2, route_name,
                      color="white", fontsize=9, ha="right", va="center", rotation=90)

        self._record_saved_file(
            self._plotter.save(fig, f"{self.config.output_dir}/fourstate_zero_motion_reference.png")
        )

    # ------------------------------------------------------------------ #
    #  Line-assignment figure, rendered once and copied into every folder
    # ------------------------------------------------------------------ #

    def _save_line_assignment_into_all_folders(
        self, line_assignment: InterleavedLineAssignment, folder_names: List[str]
    ) -> None:
        """The line-assignment figure never depends on motion or which
        table it is viewed from, so it is rendered once and copied into
        every folder rather than being recomputed six times."""
        ownership_map = line_assignment.ownership_map()

        fig, ax = plt.subplots(figsize=(10, 1.4))
        ax.imshow(ownership_map[None, :], aspect="auto", cmap="tab10", vmin=0, vmax=9)
        ax.set_yticks([])
        ax.set_xlabel("k-space line (phase-encode index, 0-based)", fontsize=9)
        ax.set_title("Which motion state owns each k-space line", color="white", fontsize=10)

        source_path = f"{self.config.output_dir}/{folder_names[0]}/line_assignment.png"
        self._record_saved_file(self._plotter.save(fig, source_path, show=False))

        for folder_name in folder_names[1:]:
            destination_dir = f"{self.config.output_dir}/{folder_name}"
            os.makedirs(destination_dir, exist_ok=True)
            shutil.copy(source_path, f"{destination_dir}/line_assignment.png")

        print(f"✅ All {len(folder_names)} folders now hold: "
              f"final_vs_groundtruth.png, kspace_splice.png, line_assignment.png")
