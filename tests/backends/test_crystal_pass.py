# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The reference backend's crystal pass and its sample mask (SEP 8).

The mask ``M`` of SEP 8 section 4.5 admits a (column, frequency) sample to the
two-branch state or zeroes it; both branches of a sample share it.
"""

import numpy as np

from solprop.backends.numpy_ref.passes.stepping import apply_sample_mask


def test_apply_sample_mask_zeroes_off_the_mask_per_column():
    # SEP 8 section 4.5, the mask M on the two-branch state (V-E1): one sample off the
    # mask in each column, at a different frequency in each.
    state = np.ones((3, 2, 5), dtype=complex)
    admitted = np.ones((3, 5), dtype=bool)
    admitted[0, 1] = admitted[1, 4] = admitted[2, 0] = False
    masked = apply_sample_mask(state, admitted)
    expected = np.ones((3, 2, 5), dtype=complex)
    expected[0, :, 1] = expected[1, :, 4] = expected[2, :, 0] = 0.0
    # Structural: a mask multiplies by exactly one or zero.
    assert np.array_equal(masked, expected)
    # A new array, so that a state aliased elsewhere is never zeroed in place.
    assert not np.shares_memory(masked, state)
    assert np.array_equal(state, np.ones((3, 2, 5), dtype=complex))
