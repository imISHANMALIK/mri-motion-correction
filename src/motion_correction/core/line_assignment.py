"""
line_assignment.py
====================

WHAT THIS FILE IS FOR
----------------------
Section 4 models an acquisition where the head holds several DIFFERENT
poses while a single slice's k-space is being collected -- for example, a
4-shot interleaved acquisition, where shot 1 collects every 4th
phase-encode line, shot 2 collects the next 4th, and so on. This file
answers one specific question: **which k-space lines does each "shot"
(acquisition state) own?**

The pattern used is an INTERLEAVED round-robin, not contiguous blocks: with
4 states and 320 lines, state 0 owns columns 0, 4, 8, ...; state 1 owns
1, 5, 9, ...; etc. This spreads each state's lines evenly across all of
k-space (both coarse, low-frequency information and fine, high-frequency
detail), rather than one state owning only the coarse or only the fine
end of the spectrum.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class InterleavedLineAssignment:
    """Computes and validates the interleaved line-ownership matrix for a
    multi-state acquisition.

    Parameters
    ----------
    n_states : int
        Number of distinct acquisition states (shots).
    n_phase : int
        Total number of phase-encode lines in the slice.
    stride : int
        Spacing between consecutive lines owned by the same state. A
        4-shot interleaved acquisition uses ``stride == n_states == 4``.
    """
    n_states: int
    n_phase: int
    stride: int

    def zero_indexed_columns(self) -> np.ndarray:
        """The line-ownership matrix as 0-indexed column numbers, ready to
        use for indexing a NumPy k-space array directly.

        Returns
        -------
        np.ndarray, shape (n_states, n_phase // stride)
            Row ``s`` lists the 0-indexed k-space columns state ``s`` owns.
        """
        return np.array([
            np.arange(state, self.n_phase, self.stride) for state in range(self.n_states)
        ])

    def one_indexed_columns(self) -> np.ndarray:
        """Same matrix, but 1-indexed -- matches how MRI k-space lines are
        conventionally numbered when printed for a human to read."""
        return self.zero_indexed_columns() + 1

    def validate_exact_partition(self) -> None:
        """Confirm the states' line sets exactly partition all
        ``n_phase`` lines: no line owned twice, none left unowned.

        Raises
        ------
        AssertionError
            If the states' line sets overlap or leave a gap.
        """
        all_lines = np.sort(self.zero_indexed_columns().ravel())
        if not np.array_equal(all_lines, np.arange(self.n_phase)):
            raise AssertionError(
                "Line assignment does not exactly partition all "
                f"{self.n_phase} phase-encode lines."
            )

    def ownership_map(self) -> np.ndarray:
        """A length-``n_phase`` array where entry ``i`` is the index of the
        state that owns k-space line ``i``. Used purely for visualizing
        "which state owns which column" as a single colour-coded strip.
        """
        ownership = np.zeros(self.n_phase, dtype=int)
        columns_by_state = self.zero_indexed_columns()
        for state in range(self.n_states):
            ownership[columns_by_state[state]] = state
        return ownership
