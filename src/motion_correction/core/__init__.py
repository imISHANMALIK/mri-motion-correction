"""
core
====

The signal-processing building blocks of this project. Every class in this
sub-package is a small, self-contained tool that operates purely on NumPy
arrays -- none of them know anything about files on disk or how to draw a
picture. That separation is deliberate: it means each class can be tested
and understood completely on its own, and the same tools are reused,
unchanged, across all four experiment pipelines.
"""
