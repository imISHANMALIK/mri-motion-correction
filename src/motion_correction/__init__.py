"""
motion_correction
==================

A class-based Python package that simulates realistic patient head motion
in brain MRI scans and studies how that motion corrupts the final image.

WHY THIS PACKAGE EXISTS (plain-language summary)
-------------------------------------------------
When a patient moves their head during an MRI scan, the picture comes out
blurred or ghosted. Before you can teach a computer to *remove* that motion
(motion correction), you first need a trustworthy way to *create* it on
purpose, on top of a real, clean scan, so you know exactly what motion was
added and can check whether a correction method actually removes it.

This package is that motion-simulation toolkit. It is organized the same
way a medical-imaging deep-learning research codebase usually is: instead
of one long notebook full of loose functions and global variables, every
distinct responsibility is its own class with a single, clearly-named job.

PACKAGE LAYOUT
---------------
    motion_correction/
        config.py                -> plain-data "settings" objects (dataclasses).
                                     Nothing in here *does* anything; it only
                                     describes *what* to do (which file, which
                                     slice, which random seed, etc).
        core/                     -> the actual signal-processing building
                                     blocks (Fourier transforms, rigid-body
                                     motion, random motion sampling, coil
                                     combination, image-quality metrics).
                                     These classes have no knowledge of files
                                     or plots -- they only operate on NumPy
                                     arrays that are handed to them.
        io/                       -> everything related to reading the raw
                                     scanner data off disk (the HDF5 file and
                                     its embedded XML header).
        visualization/            -> everything related to drawing and saving
                                     figures. No science happens in here --
                                     it only takes already-computed arrays and
                                     turns them into PNG files.
        pipelines/                -> one class per experiment ("Section 1"
                                     through "Section 4" from the original
                                     research notebooks). Each pipeline class
                                     wires the pieces above together into a
                                     single `.run()` method that reproduces,
                                     end to end, everything that section's
                                     original notebook used to do.

HOW TO RUN EVERYTHING END TO END
----------------------------------
See `run_pipeline.py` at the repository root. It builds each pipeline class
with its default configuration and calls `.run()` on it, in order, so a
single command reproduces every figure this project produces.
"""
