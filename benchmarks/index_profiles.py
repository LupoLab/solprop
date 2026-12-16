# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The cases of SEP 57's benchmark set: a graded-index fibre on a free-space grid.

The fibre of SEP 57 section 2 (26 um core radius, Delta = 0.0088, fused silica) pumped
at 1064 nm with a centred Gaussian beam of 10 um waist and 50 kW peak power, the use
case's. Each case runs ten intervals of the lattice's default spacing, ``z_p / 20``,
on a fixed schedule replayed by the low-storage march, and each has a twin without the
profile on the same schedule, against which the profile's cost is read (section 6.3).

The time grids are the use case's 40 ps window from 600 nm to 2.4 um (the long limit
of SEP 57's worked example) for the radial cases and the envelope case, and a 6 ps
window of the same limits for the Cartesian field-grid case. The Cartesian grid is
128 x 128 points over +-45 um: the one-half rule at the active band's top (545 nm)
needs a spacing of at most 0.71 um.
"""

import dataclasses
import math
from typing import Any

from benchmarks.registry import CASES, SuiteError

RADIUS, CONTRAST = 26e-6, 0.0088
Z_P = math.pi * RADIUS / math.sqrt(2 * CONTRAST)
SPACING = Z_P / 20
"""The lattice's default interval for the fibre, m: the cases' fixed step."""


def guide_grids(name: str) -> tuple[Any, Any]:
    """Return a case's time and transverse grids."""
    from solprop.grid import (  # noqa: PLC0415
        EnvelopeGrid,
        FieldGrid,
        FreeGrid,
        RadialGrid,
    )

    case = CASES[name]
    limits = (600e-9, 2.4e-6)
    if "envelope" in name:
        grid = EnvelopeGrid.from_limits(case.length, 1064e-9, limits, 40e-12, thg=False)
    elif "cartesian" in name:
        grid = FieldGrid.from_limits(case.length, 1064e-9, limits, 6e-12)
    else:
        grid = FieldGrid.from_limits(case.length, 1064e-9, limits, 40e-12)
    if "cartesian" in name:
        size = case.dimensions[0]
        return grid, FreeGrid(45e-6, size, 45e-6, size)
    return grid, RadialGrid(3 * RADIUS, case.dimensions[0])


def guide(name: str, settings: Any) -> Any:
    """Build a case: the fibre, or its twin without the profile, and the beam."""
    from solprop.driver import Simulation  # noqa: PLC0415
    from solprop.nonlinear.raman import (  # noqa: PLC0415
        DampedOscillator,
        RamanResponse,
        undamped_dephasing,
    )
    from solprop.nonlinear.responses import KerrResponse  # noqa: PLC0415
    from solprop.physdata import fused_silica  # noqa: PLC0415
    from solprop.physdata.nonlinear_data import chi3_from_n2  # noqa: PLC0415
    from solprop.profiles import Linear  # noqa: PLC0415
    from solprop.pulses import GaussianPulse, SpatialPulse  # noqa: PLC0415
    from solprop.spatial import SpatialMedium  # noqa: PLC0415
    from solprop.stats import StatsSpec  # noqa: PLC0415
    from solprop.transverse_profile import PowerLawProfile  # noqa: PLC0415

    if name not in CASES:
        raise SuiteError(f"index-profile builder not implemented for {name}")
    grid, space = guide_grids(name)
    plain = name.endswith("_plain")
    if plain:
        profile = None
    elif "taper" in name:
        # A radius taper to 22.5 um over a centimetre: what varies is a few numbers
        # a plane (section 4.5).
        profile = PowerLawProfile(CONTRAST, Linear(RADIUS, 22.5e-6, 1e-2))
    else:
        profile = PowerLawProfile(CONTRAST, RADIUS)
    # Fused silica's n2, 2.6e-20 m^2/W (0.82 of it instantaneous beside a Raman term).
    chi3 = chi3_from_n2(2.6e-20, 1.45)
    if "raman" in name:
        responses = [
            KerrResponse(0.82 * chi3, thg=False),
            RamanResponse(
                (DampedOscillator(4e-23, 2 * math.pi * 13e12, undamped_dephasing()),),
                thg=False,
            ),
        ]
    else:
        responses = [KerrResponse(chi3, thg=False)]
    fwhm = 1e-12 if "cartesian" in name and "envelope" not in name else 10e-12
    pulse = SpatialPulse(
        GaussianPulse(wavelength=1064e-9, fwhm=fwhm, energy=5e4 * fwhm * 1.064),
        10e-6,
    )
    return Simulation.from_free(
        grid,
        space,
        SpatialMedium(fused_silica(), profile=profile),
        responses,
        pulse,
        settings=dataclasses.replace(settings, stats=StatsSpec(names=())),
        noise=None,
        absorber=False,
    )
