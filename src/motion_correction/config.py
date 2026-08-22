"""
config.py
=========

WHAT THIS FILE IS FOR
----------------------
Every notebook in the original project started with a "Control Panel" cell:
a block of plain variables (file paths, which slice to use, a random seed,
how many motion states, etc.) that the rest of the notebook depended on.

This file is the class-based replacement for those control panels. Each
class below is a *dataclass* -- a class whose only job is to hold settings,
with no behaviour of its own. You create one, optionally change a few
values, and then hand it to a pipeline class (see `pipelines/`) which reads
the settings and does the actual work.

Keeping settings separate from logic like this is standard practice in
medical deep-learning research code: it means you can re-run an experiment
with a different slice, seed, or severity list just by constructing a new
config object -- you never have to edit the code that does the computation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Tuple


# =============================================================================
#  MOTION SEVERITY LEVELS
# =============================================================================
#
# Real, uncorrected head motion during an MRI scan is never one fixed
# number (Zaitsev, Maclaren & Herbst 2015, J Magn Reson Imaging 42:887-901).
# Instead of a lookup table of fixed poses, this project represents each
# severity band as a zero-mean Gaussian distribution over rotation and
# (x, y) translation. A "pose" is then a single random draw from that
# distribution (see core/motion_sampler.py).
#
# The sigma (spread) of each band is chosen so the six bands step through
# the ranges reported in the literature:
#   - Resting/involuntary drift        : Laustsen et al. 2022, Magn Reson Med
#   - Awake paediatric motion          : Eichhorn et al. 2021, Front. Radiol.
#   - Simulated severe motion (~15 deg): Olsson et al. 2024, PLOS ONE
#   - Motion as a random process       : Shaw et al. 2020, IEEE TMI 39(9)
#
# These six levels are reused, unchanged, by every pipeline in this project
# so that Sections 1-4 all remain directly comparable to one another.
# =============================================================================

@dataclass(frozen=True)
class MotionSeverityLevel:
    """One named severity band: a zero-mean Gaussian distribution over
    rotation (degrees) and (x, y) translation (millimetres).

    Attributes
    ----------
    name : str
        Human-readable label, e.g. "Moderate".
    sigma_rot_deg : float
        Standard deviation of the rotation Gaussian, in degrees.
    sigma_trans_mm : float
        Standard deviation of the translation Gaussian (same sigma is used
        independently for both the x and y directions), in millimetres.
    """
    name: str
    sigma_rot_deg: float
    sigma_trans_mm: float


#: The six standard severity bands used throughout this project, from a
#: patient lying perfectly still ("None") to gross, uncooperative-patient
#: movement ("Severe"). See the module docstring above for the literature
#: basis behind each number.
STANDARD_MOTION_SEVERITY_LEVELS: Tuple[MotionSeverityLevel, ...] = (
    MotionSeverityLevel(name="None",        sigma_rot_deg=0.00, sigma_trans_mm=0.00),
    MotionSeverityLevel(name="Micro-drift",  sigma_rot_deg=0.20, sigma_trans_mm=0.20),
    MotionSeverityLevel(name="Mild",         sigma_rot_deg=0.50, sigma_trans_mm=0.60),
    MotionSeverityLevel(name="Moderate",     sigma_rot_deg=1.00, sigma_trans_mm=1.20),
    MotionSeverityLevel(name="Noticeable",   sigma_rot_deg=1.80, sigma_trans_mm=2.20),
    MotionSeverityLevel(name="Severe",       sigma_rot_deg=4.50, sigma_trans_mm=5.00),
)


# =============================================================================
#  REPOSITORY PATHS
# =============================================================================

@dataclass
class RepositoryPaths:
    """Resolves every input/output path this project needs, all relative to
    the repository root, so no pipeline ever has to hard-code a path.

    Parameters
    ----------
    repo_root : str, optional
        Absolute path to the repository root. If not given, it is inferred
        as the parent directory of this ``src/`` package -- i.e. calling
        ``RepositoryPaths()`` with no arguments "just works" no matter where
        the code is run from, as long as the package stays inside the repo.
    h5_filename : str
        Name of the raw fastMRI brain HDF5 file, inside ``data/raw/``.
    """
    repo_root: str = field(default_factory=lambda: _infer_repo_root())
    h5_filename: str = "file_brain_AXFLAIR_200_6002425.h5"

    @property
    def data_dir(self) -> str:
        return os.path.join(self.repo_root, "data", "raw")

    @property
    def h5_path(self) -> str:
        path = os.path.join(self.data_dir, self.h5_filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Raw k-space file not found: {path}")
        return path

    def output_dir(self, section_name: str) -> str:
        """Return ``outputs/<section_name>/``, creating it if needed."""
        out_dir = os.path.join(self.repo_root, "outputs", section_name)
        os.makedirs(out_dir, exist_ok=True)
        return out_dir


def _infer_repo_root() -> str:
    """`src/motion_correction/config.py` -> walk up two directories to reach
    the repository root (the folder that contains `src/`, `data/`, etc.)."""
    this_file = os.path.abspath(__file__)
    package_dir = os.path.dirname(this_file)      # .../src/motion_correction
    src_dir = os.path.dirname(package_dir)         # .../src
    return os.path.dirname(src_dir)                # repo root


# =============================================================================
#  DISPLAY SETTINGS (shared by every pipeline's figures)
# =============================================================================

@dataclass
class DisplaySettings:
    """Controls how magnitude images are normalized before being shown.

    percentile_clip : float
        Pixel intensities above this percentile are clipped before scaling
        to [0, 1]. This keeps a handful of very bright outlier pixels from
        washing out the contrast of the rest of the brain in the figure.
    """
    percentile_clip: float = 99.5


# =============================================================================
#  PER-SECTION CONTROL PANELS
# =============================================================================

@dataclass
class Section1Config:
    """Settings for Section 1: image-space rigid motion on the RSS image.

    demo_slice : int
        Which slice of the ``reconstruction_rss`` volume to corrupt.
    rng_seed : int
        Seed for the random number generator that draws one pose per
        severity level. The pose is still a genuine random draw -- the seed
        only makes a given run of the pipeline reproducible.
    n_resampling_draws : int
        How many independent poses to draw per severity level for the
        "proof of resampling" scatter plot (demonstrates that a severity
        level is a distribution, not one fixed pose).
    severity_levels : tuple of MotionSeverityLevel
        The severity bands to simulate. Defaults to the six standard bands.
    paths : RepositoryPaths
        Resolves input/output file locations.
    display : DisplaySettings
        Shared display/normalization settings.
    """
    demo_slice: int = 0
    rng_seed: int = 20260727
    n_resampling_draws: int = 300
    severity_levels: Tuple[MotionSeverityLevel, ...] = STANDARD_MOTION_SEVERITY_LEVELS
    paths: RepositoryPaths = field(default_factory=RepositoryPaths)
    display: DisplaySettings = field(default_factory=DisplaySettings)

    @property
    def output_dir(self) -> str:
        return self.paths.output_dir("section_1")


@dataclass
class Section2Config:
    """Settings for Section 2: per-coil k-space round-trip under motion."""
    slice_idx: int = 0
    rng_seed: int = 20260727
    severity_levels: Tuple[MotionSeverityLevel, ...] = STANDARD_MOTION_SEVERITY_LEVELS
    paths: RepositoryPaths = field(default_factory=RepositoryPaths)
    display: DisplaySettings = field(default_factory=DisplaySettings)
    grid_columns: int = 5   # coils-per-row when drawing the "every coil" grids

    @property
    def output_dir(self) -> str:
        return self.paths.output_dir("section_2")


@dataclass
class Section3Config:
    """Settings for Section 3: coil-wise motion vs. direct RSS motion
    ("Path A vs Path B") commutativity validation."""
    slice_idx: int = 0
    rng_seed: int = 20260727
    severity_levels: Tuple[MotionSeverityLevel, ...] = STANDARD_MOTION_SEVERITY_LEVELS
    paths: RepositoryPaths = field(default_factory=RepositoryPaths)
    display: DisplaySettings = field(default_factory=DisplaySettings)
    rss_validation_tolerance: float = 1e-4   # max allowed relative error vs file's own RSS

    @property
    def output_dir(self) -> str:
        return self.paths.output_dir("section_3")


@dataclass
class Section4Config:
    """Settings for Section 4: 4-state interleaved motion during
    acquisition.

    n_states : int
        Number of distinct head poses held during the (simulated)
        acquisition of one slice.
    line_stride : int
        The phase-encode lines are split round-robin across the states:
        state ``s`` (0-indexed) owns k-space columns ``s, s + stride,
        s + 2*stride, ...``. Normally equal to ``n_states`` (a 4-shot
        interleaved acquisition uses stride 4).
    rot_step_sigma_deg / trans_step_sigma_px : float
        Step size (standard deviation) of the random walk that generates
        one pose per state -- see core/motion_trajectory.py.
    trajectory_seed : int
        Seed for the random walk, for a reproducible run.
    """
    slice_idx: int = 0
    n_states: int = 4
    line_stride: int = 4
    rot_step_sigma_deg: float = 1.5
    trans_step_sigma_px: float = 2.5
    trajectory_seed: int = 20260727
    paths: RepositoryPaths = field(default_factory=RepositoryPaths)
    display: DisplaySettings = field(default_factory=DisplaySettings)
    rss_validation_tolerance: float = 1e-4
    #: The line-assignment matrix below assumes 320 phase-encode lines
    #: (this dataset's slices). Set to None to skip this check for a
    #: dataset with a different matrix size.
    expected_n_phase: int = 320
    #: Which coil to use for the illustrative "clean vs. spliced k-space"
    #: figure (S9c) -- purely a display choice, any coil works.
    display_coil_idx: int = 0

    @property
    def output_dir(self) -> str:
        return self.paths.output_dir("section_4")
