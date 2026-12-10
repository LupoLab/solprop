# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal package and its error exist where the rest of the package expects them.

SEP 8 Phase 0: ``solprop.crystal`` holds the plane-wave physics of birefringent
second-order crystals, and every refusal in it raises :class:`CrystalError`.
"""

import importlib

import solprop
from solprop.exceptions import CrystalError, SolpropError


def test_crystal_error_is_a_solprop_error():
    assert issubclass(CrystalError, SolpropError)
    assert issubclass(CrystalError, ValueError)


def test_crystal_package_imports():
    crystal = importlib.import_module("solprop.crystal")
    assert "rotate_tensor" in crystal.__all__
    # A submodule of solprop is a lazy attribute of the package (PEP 562).
    assert solprop.crystal is crystal
