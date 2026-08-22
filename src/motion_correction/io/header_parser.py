"""
header_parser.py
==================

WHAT THIS FILE IS FOR
----------------------
Every fastMRI HDF5 file carries, embedded inside it, an XML header written
in the ISMRMRD format (the standard MRI raw-data metadata format). That
header describes the scan's real-world geometry: how big a physical area
(field of view, in millimetres) was imaged, and how many pixels the final
reconstruction has.

This class extracts exactly the two numbers this project needs from that
header:

    1. **Pixel spacing** (millimetres per pixel) -- lets every pipeline
       convert a motion severity defined in millimetres (grounded in the
       research literature) into the right number of pixels for THIS
       scan's actual resolution, instead of assuming a fixed constant.
    2. **Reconstruction matrix shape** -- the final image size, used to
       centre-crop the (larger, oversampled) raw coil images down to match
       the scanner's own finished reconstruction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ScanGeometry:
    """The two scan-geometry facts this project needs, extracted from the
    ISMRMRD header.

    Attributes
    ----------
    pixel_spacing_mm : float
        Millimetres per pixel in the reconstruction-space image.
    recon_matrix_shape : (int, int)
        The (x, y) matrix size of the reconstruction-space image, i.e. the
        shape every image in this project is ultimately cropped down to.
    """
    pixel_spacing_mm: float
    recon_matrix_shape: tuple


class IsmrmrdHeaderParser:
    """Parses the ``<reconSpace>`` block of an ISMRMRD XML header string.

    The ``reconSpace`` block describes the scanner's OWN final
    reconstruction geometry -- as opposed to ``encodedSpace``, which
    describes the (larger, oversampled) raw acquisition matrix. Using
    ``reconSpace`` consistently is what makes pixel counts and physical
    distances comparable across every pipeline in this project.
    """

    #: Matches the whole <reconSpace>...</reconSpace> block.
    _RECON_SPACE_PATTERN = re.compile(r"<reconSpace>.*?</reconSpace>", re.DOTALL)
    #: Matches the <matrixSize>...</matrixSize> block, within reconSpace.
    _MATRIX_SIZE_PATTERN = re.compile(r"<matrixSize>.*?</matrixSize>", re.DOTALL)
    #: Matches the <fieldOfView_mm>...</fieldOfView_mm> block, within reconSpace.
    _FOV_PATTERN = re.compile(r"<fieldOfView_mm>.*?</fieldOfView_mm>", re.DOTALL)
    #: Matches a single <x>NNN</x> or <y>NNN</y> tag's numeric content.
    _AXIS_X_PATTERN = re.compile(r"<x>([\d.]+)</x>")
    _AXIS_Y_PATTERN = re.compile(r"<y>([\d.]+)</y>")

    def parse(self, header_xml: str) -> ScanGeometry:
        """Extract pixel spacing and reconstruction matrix shape from a raw
        ISMRMRD header XML string.

        Parameters
        ----------
        header_xml : str
            The decoded contents of the HDF5 file's ``ismrmrd_header``
            dataset.

        Returns
        -------
        ScanGeometry
        """
        recon_block = self._require_match(self._RECON_SPACE_PATTERN, header_xml, "reconSpace")

        matrix_block = self._require_match(self._MATRIX_SIZE_PATTERN, recon_block, "matrixSize")
        fov_block = self._require_match(self._FOV_PATTERN, recon_block, "fieldOfView_mm")

        recon_matrix_x = int(float(self._require_match(self._AXIS_X_PATTERN, matrix_block, "matrixSize.x")))
        recon_matrix_y = int(float(self._require_match(self._AXIS_Y_PATTERN, matrix_block, "matrixSize.y")))
        recon_fov_x_mm = float(self._require_match(self._AXIS_X_PATTERN, fov_block, "fieldOfView_mm.x"))

        pixel_spacing_mm = recon_fov_x_mm / recon_matrix_x

        return ScanGeometry(
            pixel_spacing_mm=pixel_spacing_mm,
            recon_matrix_shape=(recon_matrix_x, recon_matrix_y),
        )

    @staticmethod
    def _require_match(pattern: re.Pattern, text: str, what: str) -> str:
        match = pattern.search(text)
        if match is None:
            raise ValueError(f"Could not find {what!r} in the ISMRMRD header.")
        return match.group(1) if match.groups() else match.group(0)
