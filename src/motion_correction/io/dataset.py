"""
dataset.py
===========

WHAT THIS FILE IS FOR
----------------------
This is the one class in the whole project that ever opens the raw HDF5
file. Every pipeline asks this class for exactly the data it needs (a
single slice's raw k-space, the scanner's own finished RSS reconstruction,
the scan geometry) instead of reading the file itself -- so there is one
place responsible for "how do we read a fastMRI brain file", and every
pipeline can stay focused on "what do we do with that data".

Reading only one slice at a time (rather than the whole multi-slice volume)
keeps memory use small and matches how the original notebooks were written
for Sections 2-4, which all only ever needed a single slice.
"""

from __future__ import annotations

from dataclasses import dataclass

import h5py
import numpy as np

from motion_correction.io.header_parser import IsmrmrdHeaderParser, ScanGeometry


@dataclass(frozen=True)
class SliceKspace:
    """Raw per-coil k-space for one slice, plus the scan geometry needed to
    interpret it.

    Attributes
    ----------
    kspace : np.ndarray, complex64, shape (n_coils, n_freq, n_phase)
        Raw k-space, one 2-D array per receiver coil.
    n_coils, n_freq, n_phase : int
        Convenience copies of ``kspace.shape``.
    geometry : ScanGeometry
        Pixel spacing and reconstruction-matrix shape for this scan.
    """
    kspace: np.ndarray
    n_coils: int
    n_freq: int
    n_phase: int
    geometry: ScanGeometry


class FastMRIBrainDataset:
    """Reads slices out of a single fastMRI brain HDF5 file.

    Parameters
    ----------
    h5_path : str
        Absolute path to the ``.h5`` file (see
        ``config.RepositoryPaths.h5_path``).
    """

    #: Dataset name inside the HDF5 file holding raw per-coil k-space.
    _KSPACE_DATASET = "kspace"
    #: Dataset name holding the scanner's own finished RSS reconstruction.
    _RSS_DATASET = "reconstruction_rss"
    #: Dataset name holding the embedded ISMRMRD XML header.
    _HEADER_DATASET = "ismrmrd_header"

    def __init__(self, h5_path: str):
        self._h5_path = h5_path
        self._header_parser = IsmrmrdHeaderParser()

    # ------------------------------------------------------------------ #
    #  Metadata
    # ------------------------------------------------------------------ #

    def read_scan_geometry(self) -> ScanGeometry:
        """Read and parse the ISMRMRD header, without loading any image or
        k-space data."""
        with h5py.File(self._h5_path, "r") as f:
            header_xml = self._decode_header(f[self._HEADER_DATASET][()])
        return self._header_parser.parse(header_xml)

    def count_slices(self) -> int:
        """Number of slices available in the k-space dataset."""
        with h5py.File(self._h5_path, "r") as f:
            return int(f[self._KSPACE_DATASET].shape[0])

    # ------------------------------------------------------------------ #
    #  Data
    # ------------------------------------------------------------------ #

    def read_slice_kspace(self, slice_idx: int) -> SliceKspace:
        """Read raw per-coil k-space for exactly one slice, without loading
        any other slice.

        Parameters
        ----------
        slice_idx : int
            Which slice to read.

        Returns
        -------
        SliceKspace
        """
        with h5py.File(self._h5_path, "r") as f:
            n_slices_total = f[self._KSPACE_DATASET].shape[0]
            if not (0 <= slice_idx < n_slices_total):
                raise IndexError(
                    f"slice_idx={slice_idx} out of range for {n_slices_total} slices"
                )
            kspace = f[self._KSPACE_DATASET][slice_idx]  # complex64, (n_coils, n_freq, n_phase)
            header_xml = self._decode_header(f[self._HEADER_DATASET][()])

        geometry = self._header_parser.parse(header_xml)
        n_coils, n_freq, n_phase = kspace.shape

        return SliceKspace(
            kspace=kspace,
            n_coils=n_coils,
            n_freq=n_freq,
            n_phase=n_phase,
            geometry=geometry,
        )

    def read_rss_slice(self, slice_idx: int) -> np.ndarray:
        """Read the scanner's own finished RSS reconstruction for one
        slice -- used both as a demo image (Section 1) and as a
        ground-truth reference to validate a manually recomputed RSS image
        against (Sections 3 & 4).
        """
        with h5py.File(self._h5_path, "r") as f:
            n_slices_total = f[self._RSS_DATASET].shape[0]
            if not (0 <= slice_idx < n_slices_total):
                raise IndexError(
                    f"slice_idx={slice_idx} out of range for {n_slices_total} slices"
                )
            return f[self._RSS_DATASET][slice_idx]  # float32, (H, W)

    def read_rss_volume(self) -> np.ndarray:
        """Read the scanner's own finished RSS reconstruction for EVERY
        slice at once. Only used by Section 1, which works purely in image
        space and never needs the (much larger) raw k-space volume.
        """
        with h5py.File(self._h5_path, "r") as f:
            return f[self._RSS_DATASET][()]  # float32, (n_slices, H, W)

    # ------------------------------------------------------------------ #
    #  Internal helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _decode_header(raw_header) -> str:
        if isinstance(raw_header, bytes):
            return raw_header.decode("utf-8")
        return raw_header
