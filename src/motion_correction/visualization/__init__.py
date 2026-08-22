"""
visualization
=============

Everything related to drawing and saving figures. No science happens in
this sub-package -- it only takes arrays that some other class has already
computed and turns them into PNG files on disk. Keeping plotting code
completely separate from the numerical pipelines means the pipelines stay
readable as "what is the experiment", not "how do I lay out a matplotlib
grid".
"""
