# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared haCC helium and argon TDCIS records for the tests, with no provider import.

The tiny custom basis is the provider's own consumer example (edges 0 to 12 bohr,
order 6, particle l of 2): unconverged and fast, used only for contract checks.
The preset records mirror the provider's two qualified presets at definition
version 1; their numbers are the provider's, in SI. The tiny argon TDCIS basis has
the same axis; the fake provider serves both atoms from one coupled-channel plan.
"""

import dataclasses
import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np

from solprop.constants import AU_ENERGY, AU_TIME, BOHR_RADIUS
from solprop.nonlinear.tdse import (
    HaccBasis,
    TDCISBasis,
    TDSEAtomicWindow,
    TDSECalibration,
    TDSEGasResponse,
    TDSESampling,
)

A0 = BOHR_RADIUS
"""Bohr radius in m (CODATA, the provider's value)."""

HELD_WINDOW = TDSEAtomicWindow(continuation="none")
"""The automatic window with the held source of SEP 26.

Its duration comes from the request's ``trange``, as for ``"auto"``. The default
continues the escaped electrons (SEP 60) and needs the provider's escaped norm; the
tests of the held source, and those whose fake provider reports no norm, name this.
"""

PRESET_IDENTITIES = {
    1: "hacc-helium-1-v2-254fab52fa87802d",
    2: "hacc-helium-5-v2-1e08eb9be2444e51",
}
"""The provider's version-2 preset identities (SEP 20 section 5.7, C2)."""

FAST_PRESET_IDENTITIES = {
    1: "hacc-helium-1-fast-v2-8723f4fcee3607cc",
    2: "hacc-helium-5-fast-v2-b268296e13a2b491",
}
"""The provider's version-2 fast-variant identities (particle l up to 50)."""

PRESET_NUMERICS = (125.0, 0.065, 0.996)
"""The helium presets' cut (hartree), ``rk84`` step ceiling (au) and step margin."""

PRESET_ANGULAR_ORDER = {"standard": 90, "fast": 50}
"""Each variant's largest particle angular momentum."""

PRESET_EXCITED_ORDER = 40
"""The standard haCC(5) preset's largest one on the channels with an excited ion."""

PRESET_INTENSITY = {"standard": 8.0e18, "fast": 2.0e18}
"""Each variant's largest qualified peak intensity in W/m^2."""

PRESET_RECORDS = {
    1: {"accuracy": 0.0013, "box_sensitivity": 0.0019, "gauge_sensitivity": 0.0012},
    2: {"accuracy": 0.0013, "box_sensitivity": 0.0020, "gauge_sensitivity": 0.0011},
}
"""The helium presets' recorded sensitivities, the same for both variants."""

PRESET_EDGES_BOHR = (0.0, 0.5, 1.0, 2.0, 4.0, *(4.0 * k for k in range(2, 26)))
"""The helium presets' axis: 80 bohr unscaled, then 20 bohr of scaled elements."""

ARGON_PRESET_IDENTITY = "tdcis-argon-v1-c5f5364e1bf41f42"
"""The provider's version-1 argon TDCIS preset identity."""

ARGON_ANGULAR_ORDER = 30
"""The argon preset's largest angular momentum."""

ARGON_NUMERICS = (125.0, 0.02045, 0.9)
"""The argon preset's cut (hartree), RK4 step ceiling (au) and step margin."""

ARGON_EDGES_BOHR = (
    0.0,
    *(2.0**k for k in range(-5, 3)),
    *(4.0 * k for k in range(2, 21)),
)
"""The argon preset's axis: eight short elements at the core, then 4 bohr each."""

ARGON_RECORDS = {
    "accuracy": 0.0128,
    "remainder_accuracy": 0.0046,
    "box_sensitivity": 0.0123,
    "gauge_sensitivity": 6.9e-5,
}
"""The argon preset's recorded sensitivities."""

ARGON_MAX_PEAK_INTENSITY = 2.0e18
"""The largest envelope intensity of the argon preset's qualification, in W/m^2."""


def tiny_basis(**changes: object) -> HaccBasis:
    """Return the provider's tiny unconverged custom haCC(1) basis.

    Parameters
    ----------
    **changes : object
        Field replacements.

    Returns
    -------
    HaccBasis
        Custom record, ``preset=None``.
    """
    basis = HaccBasis(
        1,
        1,
        tuple(x * A0 for x in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0)),
        (6,) * 6,
        "particle",
        2,
        12 * A0,
        0.15,
        6,
        1.0 / A0,
        4 * A0,
        30 * AU_ENERGY,
        0.05,
        source="tiny unconverged custom basis for contract tests",
    )
    return dataclasses.replace(basis, **changes) if changes else basis


def preset_basis(ions: int = 1, variant: str = "standard") -> HaccBasis:
    """Return a record equal to the provider's qualified preset at version 1.

    Parameters
    ----------
    ions : int
        1 for haCC(1), 2 for haCC(5).
    variant : {'standard', 'fast'}
        The provider's numerics variant.

    Returns
    -------
    HaccBasis
        Preset record with the provider's identity.
    """
    return HaccBasis(
        ions,  # pyright: ignore[reportArgumentType] - the tests pass 1 or 2
        6,
        tuple(x * A0 for x in PRESET_EDGES_BOHR),
        (10,) * (len(PRESET_EDGES_BOHR) - 1),
        "particle",
        PRESET_ANGULAR_ORDER[variant],
        80.0 * A0,
        0.10,
        20,
        0.5 / A0,
        20.0 * A0,
        PRESET_NUMERICS[0] * AU_ENERGY,
        PRESET_NUMERICS[1],
        "rk84",
        excited_order=(
            PRESET_EXCITED_ORDER if (ions, variant) == (2, "standard") else None
        ),
        source="provider preset evidence (contract test copy)",
        preset=(PRESET_IDENTITIES if variant == "standard" else FAST_PRESET_IDENTITIES)[
            ions
        ],
    )


def argon_preset_basis() -> TDCISBasis:
    """Return a record equal to the provider's argon TDCIS preset at version 1.

    Returns
    -------
    TDCISBasis
        Preset record with the provider's identity.
    """
    return TDCISBasis(
        "experimental_holes",
        tuple(x * A0 for x in ARGON_EDGES_BOHR),
        (6,) * 8 + (10,) * (len(ARGON_EDGES_BOHR) - 9),
        ARGON_ANGULAR_ORDER,
        80.0 * A0,
        0.15,
        16,
        1.0 / A0,
        16.0 * A0,
        ARGON_NUMERICS[0] * AU_ENERGY,
        ARGON_NUMERICS[1],
        source="provider preset evidence (contract test copy)",
        preset=ARGON_PRESET_IDENTITY,
    )


def tiny_argon_basis(**changes: object) -> TDCISBasis:
    """Return a tiny unconverged argon TDCIS basis on the tiny haCC axis.

    Parameters
    ----------
    **changes : object
        Field replacements.

    Returns
    -------
    TDCISBasis
        Custom record with a mixed gauge at 4 bohr.
    """
    basis = TDCISBasis(
        "experimental_holes",
        tuple(x * A0 for x in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0)),
        (6,) * 6,
        2,
        12 * A0,
        0.15,
        6,
        1.0 / A0,
        4 * A0,
        30 * AU_ENERGY,
        0.05,
        source="tiny unconverged argon basis for contract tests",
    )
    return dataclasses.replace(basis, **changes) if changes else basis


def argon_response(
    basis: TDCISBasis | None = None, **changes: object
) -> TDSEGasResponse:
    """Return an argon TDCIS response with the cubic replacement at scale one.

    Parameters
    ----------
    basis : TDCISBasis or None
        The basis; the tiny argon basis by default.
    **changes : object
        Keyword replacements of the response, for example ``kerr_model``.

    Returns
    -------
    TDSEGasResponse
        Validated ``optmat_cubic`` response with ``TDSESampling(4)`` and an 8 fs
        window unless replaced.
    """
    basis = tiny_argon_basis() if basis is None else basis
    values: dict[str, object] = {
        "target": "argon",
        "basis": basis,
        "max_atomic_step": basis.max_step_au * AU_TIME,
        "kerr_model": "optmat_cubic",
        "remainder_scale": 1.0,
        "calibration": calibration(basis),
        "sampling": TDSESampling(4),
        "model": "tdcis",
        "atomic_window": TDSEAtomicWindow(8e-15, 1e-15, "none"),
    }
    values.update(changes)
    return TDSEGasResponse(**values)  # pyright: ignore[reportArgumentType] - test keywords


def calibration(basis: HaccBasis | TDCISBasis) -> TDSECalibration:
    """Return a research calibration record for a haCC or TDCIS basis.

    Parameters
    ----------
    basis : HaccBasis or TDCISBasis
        The basis the record documents.

    Returns
    -------
    TDSECalibration
        Research record with an explicit limitation and no uncertainty.
    """
    return TDSECalibration(
        f"sep20-test-{basis.identity[:12]}",
        "research",
        basis.identity,
        (62e-9, 1.6e-6),
        source="contract test",
        limitations=("contract test only; no atomic accuracy claim",),
    )


def hacc_response(basis: HaccBasis | None = None, **changes: object) -> TDSEGasResponse:
    """Return a haCC ``tdse_native`` response at scale one.

    Parameters
    ----------
    basis : HaccBasis or None
        The basis; the tiny custom basis by default.
    **changes : object
        Keyword replacements of the response, for example ``atomic_window``.

    Returns
    -------
    TDSEGasResponse
        Validated haCC response with ``TDSESampling(1)`` and the model's default
        ``gated_derivative`` source unless replaced.
    """
    basis = tiny_basis() if basis is None else basis
    values: dict[str, object] = {
        "target": "helium",
        "basis": basis,
        "max_atomic_step": basis.max_step_au * AU_TIME,
        "kerr_model": "tdse_native",
        "remainder_scale": 1.0,
        "calibration": calibration(basis),
        "sampling": TDSESampling(4),
        "model": "hacc",
        "atomic_window": TDSEAtomicWindow(8e-15, 1e-15, "none"),
    }
    values.update(changes)
    return TDSEGasResponse(**values)  # pyright: ignore[reportArgumentType] - test keywords


# --- a fake haCC provider: doubles of the SEP 20 section 5.7 contract (C1 to C8) ------


class FakeDrivenError(Exception):
    """Stand-in for ``pyroraptor.DrivenError``."""


@dataclass(frozen=True)
class FakeBuild:
    execution_space: str = "OpenMP"
    source_revision: str = "876b72d"
    requested_threads: int = 1


@dataclass(frozen=True)
class FakeHelium:
    ions: int = 1
    neutral_square: int = 6


@dataclass(frozen=True)
class FakeArgon:
    thresholds: str = "experimental_holes"


@dataclass(frozen=True)
class FakeAngularLimit:
    particle: int | None = None
    total: int | None = None
    excited: int | None = None


@dataclass(frozen=True)
class FakeRadialBasis:
    edges: tuple[float, ...]
    orders: tuple[int, ...]


@dataclass(frozen=True)
class FakeScaling:
    radius: float
    angle: float
    infinite_order: int
    decay: float


@dataclass(frozen=True)
class FakeBasis:
    radial: FakeRadialBasis
    scaling: FakeScaling
    angular: FakeAngularLimit


@dataclass(frozen=True)
class FakeMixedGauge:
    radius: float


@dataclass(frozen=True)
class FakeVelocityGauge:
    pass


@dataclass(frozen=True)
class FakeInfo:
    rows: int
    samples: int
    spacing: float
    route: str
    substeps: int
    step_au: float
    step: float
    steps: int
    stepper: str
    radius: float
    gauge_radius: float | None
    cut_energy: float
    atom: object
    basis: object
    gauge: object
    dimension: int
    monitor_interval: int
    norm_growth_limit: float
    total_current_closed: bool
    build: FakeBuild
    shadow_order: int = 0
    outputs: str = "full"
    closure_radius: float | None = None
    kernel_cache: object = None
    shadow_route: str | None = None
    shadow_angular: object = None


@dataclass(frozen=True)
class FakeCacheRecord:
    """The provider's setup-cache record, as a cache directory makes it."""

    kind: str
    origin: str
    key: str
    path: str | None
    build_seconds: float
    load_seconds: float | None
    builder: FakeBuild
    created: str
    same_inputs: bool
    replaced: str | None = None
    write_error: str | None = None


def fake_cache_record(kind, directory, build):
    """Return a fake record of a part built into `directory` (or None without one)."""
    if directory is None:
        return None
    key = (kind[0] * 64)[:64]
    return FakeCacheRecord(
        kind=kind,
        origin="built",
        key=key,
        path=f"{directory}/{kind}-{key}.npz",
        build_seconds=1.5,
        load_seconds=None,
        builder=build,
        created="2026-12-03T00:00:00+00:00",
        same_inputs=True,
    )


@dataclass(frozen=True)
class FakeOutcome:
    failure: str = "none"
    failure_step: int | None = None

    @property
    def ok(self):
        return self.failure == "none"


@dataclass(frozen=True, eq=False)
class FakeMonitors:
    initial_norm: np.ndarray
    norm: np.ndarray
    peak_norm: np.ndarray
    monitored_step: np.ndarray
    non_finite: np.ndarray


@dataclass(frozen=True, eq=False)
class FakeShadow:
    orders: tuple[int, ...]
    charge_dipole: np.ndarray
    current: np.ndarray
    total_current: np.ndarray | None = None

    def component(self, quantity, order):
        if quantity == "total_current" and self.total_current is None:
            raise ValueError("total_current has no orders without the closure")
        return getattr(self, quantity)[:, self.orders.index(order), :]


class FakeTotalCurrentResponse(SimpleNamespace):
    pass


class FakeGridResponse(SimpleNamespace):
    pass


def manufactured_norm(fields):
    """Return a manufactured escaped norm: zero at first, rising, below one.

    ``c / (1 + c)`` with ``c`` the running sum of ``E^2`` before each sample, so it
    depends on the drive before each time only, as a provider's does.
    """
    before = np.cumsum(fields**2, axis=1) - fields**2
    return before / (1 + before)


def manufactured_currents(fields, spacing, law="pointwise"):
    """Return a manufactured (j1, j_total) with an exact order-one part.

    ``j1 = 2^-3 E``; the pointwise law adds ``2^-7 E^3 + 2^-11 E^5``; the causal law
    adds a running sum of ``2^-7 E^3``, which depends on the drive up to each time
    only. Dyadic coefficients keep the algebra exact.
    """
    first = 2.0**-3 * fields
    if law == "causal":
        rest = np.cumsum(2.0**-7 * fields**3, axis=1)
    else:
        rest = 2.0**-7 * fields**3 + 2.0**-11 * fields**5
    return first, first + rest


def manufactured_third(fields, law="pointwise"):
    """Return the exact third order of :func:`manufactured_currents`' total."""
    cubic = 2.0**-7 * fields**3
    return np.cumsum(cubic, axis=1) if law == "causal" else cubic


class FakeHaccModel:
    def __init__(self, fake, atom, basis, gauge, cut_energy, **options):
        if options and not fake.cache_keyword:
            raise TypeError("prepare() got an unexpected keyword argument 'cache'")
        self.fake = fake
        self.atom = atom
        self.basis = basis
        self.gauge = gauge
        self.cut_energy = float(cut_energy)
        fake.prepared.append((atom, basis, gauge, cut_energy))
        fake.prepare_options.append(dict(options))
        if fake.cache_keyword:
            self.neutral_cache = fake_cache_record(
                "neutral", options.get("cache"), fake.build
            )

    def memory_ledger(self):
        return SimpleNamespace(
            entries=(
                SimpleNamespace(
                    name="record",
                    bytes=self.fake.model_bytes,
                    memory_space="Host",
                    shared=True,
                ),
            )
        )

    def __enter__(self):
        self.fake.events.append("enter-model")
        return self

    def __exit__(self, *args):
        self.fake.events.append("close-model")


class FakeHaccPlan:
    def __init__(self, fake, model, **values):
        if "cache" in values and not fake.cache_keyword:
            raise TypeError("ResponsePlan() got an unexpected keyword argument 'cache'")
        fake.plan_arguments.append(dict(values))
        if fake.failure == "plan_driven" and values["rows"] == fake.fail_rows:
            raise FakeDrivenError("synthetic plan allocation failure")
        closure = fake.closure_for(model)
        if (
            values["outputs"] == "total_current"
            and values["shadow_order"] >= 1
            and not closure
        ):
            raise ValueError(
                "outputs='total_current' with a shadow needs the "
                "escaped-electron closure (a mixed gauge)"
            )
        self.fake = fake
        self.model = model
        self.closure = closure
        gauge = model.gauge
        self.info = FakeInfo(
            rows=values["rows"],
            samples=values["samples"],
            spacing=values["spacing"],
            route=values["field"],
            substeps=1,
            step_au=values["max_step_au"],
            step=values["spacing"],
            steps=values["samples"] - 1,
            stepper=values["stepper"],
            radius=model.basis.scaling.radius,
            gauge_radius=getattr(gauge, "radius", None),
            cut_energy=model.cut_energy,
            atom=model.atom,
            basis=model.basis,
            gauge=gauge,
            dimension=10,
            monitor_interval=1,
            norm_growth_limit=values["norm_growth_limit"],
            total_current_closed=closure,
            build=fake.build,
            shadow_order=values["shadow_order"],
            outputs=values["outputs"],
            closure_radius=1e-10 if closure else None,
            kernel_cache=fake_cache_record("kernel", values.get("cache"), fake.build),
            shadow_route=fake.route_reported(values),
            shadow_angular=FakeAngularLimit(total=2)
            if values.get("shadow_route") == "reduced"
            else None,
        )
        if fake.failure == "plan_info":
            self.info = dataclasses.replace(self.info, atom=FakeHelium(2, 6))
        elif fake.failure == "plan_stepper":
            self.info = dataclasses.replace(self.info, stepper="rk4")
        elif fake.failure == "plan_unqualified":
            self.info = dataclasses.replace(self.info, total_current_closed=False)
        elif fake.failure == "plan_old_flag":
            # A provider from before the flag took its present name.
            kept = {
                field.name: getattr(self.info, field.name)
                for field in dataclasses.fields(self.info)
                if field.name != "total_current_closed"
            }
            self.info = SimpleNamespace(**kept, total_current_qualified=closure)
        self.name = f"plan-{values['rows']}-{values['samples']}"

    def memory_ledger(self):
        return SimpleNamespace(
            entries=(
                SimpleNamespace(
                    name="model.record",
                    bytes=self.fake.model_bytes,
                    memory_space="Host",
                    shared=True,
                ),
                SimpleNamespace(
                    name="march.state",
                    bytes=self.info.rows * self.fake.plan_bytes,
                    memory_space="Host",
                    shared=False,
                ),
            )
        )

    def __enter__(self):
        self.fake.events.append(f"enter-{self.name}")
        return self

    def __exit__(self, *args):
        self.fake.events.append(f"close-{self.name}")

    def close(self):
        self.fake.events.append(f"close-{self.name}")

    def escape_radius(self):
        """Return the closure radius with the closure, else the box radius."""
        return _closure_radius(self.model) if self.closure else self.info.radius

    def unstable(self):
        """Whether the step is beyond the stepper's reach at the model's cut.

        The provider's limits: ``step * cut`` up to about 2.8 for RK4 and 8.16 for
        ``rk84``, in atomic units.
        """
        reach = {"rk4": 2.8, "rk84": 8.16}[self.info.stepper]
        cut = self.model.cut_energy
        return cut is not None and self.info.step_au * cut / AU_ENERGY > reach

    def evaluate(self, fields):
        fake = self.fake
        fake.calls.append(np.array(fields, copy=True))
        failure = fake.failure
        if failure in ("raise_driven", "raise_value", "raise_type", "work_then_raise"):
            if failure == "work_then_raise":
                fake.work_done += 1
            raise {
                "raise_driven": FakeDrivenError,
                "raise_value": ValueError,
                "raise_type": TypeError,
                "work_then_raise": FakeDrivenError,
            }[failure]("synthetic provider failure")
        first, total = manufactured_currents(fields, self.info.spacing, fake.law)
        if fake.response is not None:
            first, total = fake.response(fields, self.info.spacing)
        orders = (1,) if self.info.shadow_order == 1 else (1, 3)
        shadows = first[:, None, :].copy()
        if len(orders) == 2:
            # A custom law's total has whatever third order the test gives it.
            third = (
                manufactured_third(fields, fake.law)
                if fake.response is None
                else fake.third(fields, self.info.spacing)
            )
            shadows = np.stack([first, third], axis=1)
        rows, samples = fields.shape
        peak = np.max(np.abs(total), axis=1, keepdims=True)
        bound = np.broadcast_to(fake.bound_scale * peak, (rows, samples)).copy()
        monitors = FakeMonitors(
            np.ones(rows),
            np.ones(rows),
            np.ones(rows),
            np.full(rows, samples - 1, dtype=np.int64),
            np.zeros(rows, dtype=bool),
        )
        common = {
            "time": np.arange(samples) * self.info.spacing,
            "total_current": total,
            "neglected_current_bound": bound if self.closure else None,
            # The norm beyond the closure's sphere, or beyond the box without one.
            "escaped_norm": manufactured_norm(fields)
            if fake.norm is None
            else fake.norm(fields),
            "escaped_radius": self.escape_radius(),
            "monitors": monitors,
            "outcomes": tuple(FakeOutcome() for _ in range(rows)),
            "valid": np.ones((rows, samples), dtype=bool),
            "info": self.info,
        }
        if self.info.outputs == "total_current":
            raw = FakeTotalCurrentResponse(
                **common,
                shadow_total_current=shadows,
                shadow_orders=orders,
                radius=self.info.radius,
            )
        else:
            raw = FakeGridResponse(
                **common,
                # The full record's remaining observables (C4), manufactured.
                vector_potential=-np.cumsum(fields, axis=1) * self.info.spacing,
                electric_field=fields.copy(),
                outside=np.zeros_like(first),
                current=first,
                charge_dipole=np.zeros_like(first),
                shadow=FakeShadow(
                    orders,
                    np.zeros_like(shadows),
                    shadows.copy(),
                    shadows.copy() if self.closure else None,
                ),
            )
        if self.unstable():
            raw.outcomes = tuple(FakeOutcome("norm_growth", 7) for _ in range(rows))
        raw = inject(raw, failure)
        fake.responses.append(raw)
        return raw


def _closure_radius(model):
    """Return the provider's closure radius: the largest edge below the gauge's.

    The provider's rule: among the edges from the third on, the largest strictly
    below the gauge radius.
    """
    below = [
        edge
        for edge in model.basis.radial.edges[2:]
        if edge < model.gauge.radius * (1 - 1e-12)
    ]
    return below[-1]


def inject(raw, failure):  # noqa: PLR0912, PLR0915 - one malformation per branch
    """Apply one named malformation to a fake result and return it."""
    if failure is None:
        return raw
    rows = raw.total_current.shape[0]
    monitors = raw.monitors
    if failure == "row":
        raw.outcomes = (FakeOutcome("norm_growth", 7), *raw.outcomes[1:])
    elif failure == "valid":
        raw.valid[0, -1] = False
    elif failure == "labels":
        raw.shadow_orders = (1, 3)
    elif failure == "bound_none":
        raw.neglected_current_bound = None
    elif failure == "bound_negative":
        raw.neglected_current_bound[0, 0] = -1.0
    elif failure == "bound_nonfinite":
        raw.neglected_current_bound[0, 0] = np.inf
    elif failure == "bound_shape":
        raw.neglected_current_bound = raw.neglected_current_bound[:, :-1]
    elif failure == "info":
        raw.info = dataclasses.replace(raw.info, spacing=raw.info.spacing * 2)
    elif failure == "info_atom":
        raw.info = dataclasses.replace(raw.info, atom=FakeHelium(2, 6))
    elif failure == "info_unreadable":
        # An info record the provider's comparison cannot read: no atom.
        fields = {name: getattr(raw.info, name) for name in vars(raw.info)}
        del fields["atom"]
        raw.info = SimpleNamespace(**fields)
    elif failure == "wrong_type":
        return SimpleNamespace(**vars(raw))
    elif failure == "extents":
        raw.shadow_total_current = raw.shadow_total_current[:, :, :-1]
    elif failure == "current_extents":
        raw.total_current = raw.total_current[:, :-1]
    elif failure.startswith("monitor_dtype_"):
        name = failure.removeprefix("monitor_dtype_")
        wrong = np.zeros(rows, dtype=np.int32)
        raw.monitors = dataclasses.replace(monitors, **{name: wrong})
    elif failure == "monitor_shape":
        raw.monitors = dataclasses.replace(monitors, norm=np.ones(rows + 1))
    elif failure == "monitor_nonfinite":
        raw.monitors = dataclasses.replace(monitors, peak_norm=np.full(rows, np.nan))
    elif failure == "nonfinite":
        raw.total_current[0, -1] = np.nan
    elif failure == "full_shadow_missing":
        raw.shadow = None
    elif failure == "full_labels":
        raw.shadow = dataclasses.replace(raw.shadow, orders=(1, 3))
    elif failure == "escaped_missing":
        del raw.escaped_norm, raw.escaped_radius
    elif failure == "escaped_list":
        raw.escaped_norm = raw.escaped_norm.tolist()
    elif failure == "escaped_dtype":
        raw.escaped_norm = raw.escaped_norm.astype(np.float32)
    elif failure == "escaped_shape":
        raw.escaped_norm = raw.escaped_norm[:, :-1]
    elif failure == "escaped_nonfinite":
        raw.escaped_norm[0, -1] = np.nan
    elif failure == "escaped_low":
        raw.escaped_norm[0, 0] = -1e-6
    elif failure == "escaped_high":
        raw.escaped_norm[0, -1] = 1 + 1e-6
    elif failure.startswith("escaped_radius_"):
        raw.escaped_radius = {
            "bool": True,
            "integer": 1,
            "nonfinite": float("inf"),
            "zero": 0.0,
            # The gauge radius, one edge outside the closure sphere.
            "other_edge": raw.info.gauge_radius,
            # The model's radius in bohr in place of metres.
            "bohr": raw.escaped_radius / 5.29177210903e-11,
        }[failure.removeprefix("escaped_radius_")]
    elif failure == "labels_one":
        raw.shadow_orders = (1,)
    elif failure == "extents_one":
        raw.shadow_total_current = raw.shadow_total_current[:, :1, :]
    elif failure == "full_labels_one":
        raw.shadow = dataclasses.replace(raw.shadow, orders=(1,))
    return raw


@dataclass
class FakePreset:
    name: str
    variant: str
    stepper: str | None
    step_margin: float
    identity: str
    atom: object
    basis: object
    gauge: object
    cut_energy: float
    max_step_au: float
    accuracy: float
    box_sensitivity: float
    gauge_sensitivity: float
    max_peak_intensity: float
    wavelength: float
    window: float
    inner_nodes: int
    device_admissible: bool
    source: str
    fake: object = None

    def prepare(self, **options):
        return FakeHaccModel(
            self.fake, self.atom, self.basis, self.gauge, self.cut_energy, **options
        )


@dataclass
class FakeArgonPreset:
    """The provider's argon preset record: one preset, so no ``variant``."""

    name: str
    qualified: bool
    identity: str
    atom: object
    basis: object
    gauge: object
    cut_energy: float
    max_step_au: float
    step_margin: float
    accuracy: float
    remainder_accuracy: float
    box_sensitivity: float
    gauge_sensitivity: float
    max_peak_intensity: float
    wavelength: float
    window: float
    inner_nodes: int
    device_admissible: bool
    source: str
    fake: object = None

    def prepare(self):
        return FakeHaccModel(
            self.fake, self.atom, self.basis, self.gauge, self.cut_energy
        )


def fake_objects(basis: HaccBasis | TDCISBasis):
    """Return the fake provider objects describing a haCC or TDCIS basis."""
    if isinstance(basis, TDCISBasis):
        angular = FakeAngularLimit(particle=basis.angular_order)
    elif basis.angular_limit == "particle":
        angular = FakeAngularLimit(basis.angular_order, excited=basis.excited_order)
    else:
        angular = FakeAngularLimit(total=basis.angular_order)
    native = FakeBasis(
        FakeRadialBasis(basis.radial_edges, basis.radial_orders),
        FakeScaling(
            basis.scaling_radius,
            basis.scaling_angle,
            basis.infinite_order,
            basis.decay,
        ),
        angular,
    )
    gauge = (
        FakeVelocityGauge()
        if basis.gauge_radius is None
        else FakeMixedGauge(basis.gauge_radius)
    )
    if isinstance(basis, TDCISBasis):
        return FakeArgon(basis.thresholds), native, gauge
    return FakeHelium(basis.ions, basis.neutral_square), native, gauge


@dataclass(frozen=True)
class FakeKerrProtocol:
    """The provider's record of what defines a Kerr coefficient."""

    wavelength: float
    step_au: float
    angular: FakeAngularLimit
    duration: float = 1654 * AU_TIME
    samples: int = 1655
    envelope: str = "sin^4"
    window: str = "hann"
    pump_energy: float = 2.48e-19
    alpha_band: float = 0.4 * 1.602176634e-19
    gamma_band: float = 0.5 * 1.602176634e-19
    alpha_bins: int = 9
    gamma_bins: int = 11
    alpha_imaginary_au: float = 0.0
    gamma_imaginary_au: float = 0.0


@dataclass(frozen=True)
class FakeKerrCoefficient:
    """The provider's Kerr coefficient record."""

    gamma_au: float
    alpha_au: float
    residual: float
    protocol: FakeKerrProtocol


def optmat_gamma_au(material, wavelength):
    """Return optmat's Kerr coefficient of a gas in atomic units (``d = g E^3 / 6``)."""
    from solprop.constants import E_CHARGE, EPS0  # noqa: PLC0415
    from solprop.physdata import gamma3  # noqa: PLC0415

    unit = (E_CHARGE * BOHR_RADIUS) ** 4 / AU_ENERGY**3
    return 6 * EPS0 * gamma3(material, wavelength=wavelength) / unit


class FakeHacc:
    """The ``pyroraptor.hacc`` namespace of the fake."""

    AngularLimit = FakeAngularLimit
    Argon = FakeArgon
    Basis = FakeBasis
    GridResponse = FakeGridResponse
    Helium = FakeHelium
    MixedGauge = FakeMixedGauge
    TotalCurrentResponse = FakeTotalCurrentResponse
    VelocityGauge = FakeVelocityGauge

    def __init__(self, fake):
        self.fake = fake

    @property
    def kerr_coefficient(self):
        """The provider's Kerr measurement; absent from a build without it."""
        if not self.fake.kerr_function:
            raise AttributeError("kerr_coefficient")
        return self._kerr_coefficient

    def _kerr_coefficient(
        self, model, *, wavelength, max_step_au, stepper="rk4", cache=None
    ):
        fake = self.fake
        fake.kerr_calls.append(
            {
                "wavelength": wavelength,
                "max_step_au": max_step_au,
                "stepper": stepper,
                "cache": cache,
            }
        )
        fake.events.append("kerr-coefficient")
        if isinstance(fake.kerr, BaseException):
            raise fake.kerr
        if fake.kerr is not None:
            return fake.kerr
        material = "Ar" if isinstance(model.atom, FakeArgon) else "He"
        return FakeKerrCoefficient(
            gamma_au=fake.kerr_ratio * optmat_gamma_au(material, wavelength),
            alpha_au=11.9 if material == "Ar" else 1.39,
            residual=fake.kerr_residual,
            protocol=FakeKerrProtocol(
                wavelength, 1.0 / np.ceil(1.0 / max_step_au), model.basis.angular
            ),
        )

    def helium_preset(self, ions, variant="standard"):
        self.fake.preset_requests.append(ions)
        self.fake.variant_requests.append(variant)
        record = preset_basis(ions, variant)
        atom, native, gauge = fake_objects(record)
        preset = FakePreset(
            name="haCC(1)" if ions == 1 else "haCC(5)",
            variant=variant,
            stepper=record.stepper,
            step_margin=PRESET_NUMERICS[2],
            identity=(
                PRESET_IDENTITIES if variant == "standard" else FAST_PRESET_IDENTITIES
            )[ions],
            atom=atom,
            basis=native,
            gauge=gauge,
            cut_energy=record.cut_energy,
            max_step_au=record.max_step_au,
            **PRESET_RECORDS[ions],
            max_peak_intensity=PRESET_INTENSITY[variant],
            wavelength=800e-9,
            window=self.fake.preset_window,
            inner_nodes=208,
            device_admissible=self.fake.device_admissible,
            source="synthetic preset evidence",
            fake=self.fake,
        )
        for name, value in self.fake.preset_changes.items():
            setattr(preset, name, value)
        return preset

    def argon_preset(self):
        self.fake.argon_preset_calls += 1
        record = argon_preset_basis()
        atom, native, gauge = fake_objects(record)
        preset = FakeArgonPreset(
            name="argon TDCIS",
            qualified=True,
            identity=ARGON_PRESET_IDENTITY,
            atom=atom,
            basis=native,
            gauge=gauge,
            cut_energy=record.cut_energy,
            max_step_au=record.max_step_au,
            step_margin=ARGON_NUMERICS[2],
            accuracy=ARGON_RECORDS["accuracy"],
            remainder_accuracy=ARGON_RECORDS["remainder_accuracy"],
            box_sensitivity=ARGON_RECORDS["box_sensitivity"],
            gauge_sensitivity=ARGON_RECORDS["gauge_sensitivity"],
            max_peak_intensity=ARGON_MAX_PEAK_INTENSITY,
            wavelength=800e-9,
            window=90e-15,
            inner_nodes=212,
            device_admissible=self.fake.device_admissible,
            source="synthetic argon preset evidence",
            fake=self.fake,
        )
        for name, value in self.fake.preset_changes.items():
            setattr(preset, name, value)
        return preset

    def prepare(self, atom, basis, *, gauge, cut_energy=None, **options):
        return FakeHaccModel(self.fake, atom, basis, gauge, cut_energy, **options)

    def ResponsePlan(self, model, **values):  # noqa: N802 - the provider's class name
        return FakeHaccPlan(self.fake, model, **values)


@dataclass
class FakeHaccProvider:
    """A fake provider with a haCC namespace and the SAE attributes it must carry."""

    build: FakeBuild = field(default_factory=FakeBuild)
    failure: str | None = None
    fail_rows: int = 1
    law: str = "pointwise"
    response: object = None
    bound_scale: float = 0.25
    # A law for the escaped norm in place of ``manufactured_norm``.
    norm: object = None
    # The measured Kerr ratio (the model's coefficient over optmat's), by default the
    # argon ratio the tests declare, and its residual; ``kerr`` replaces the record,
    # or is an exception to raise; a build without the function has
    # ``kerr_function`` false.
    kerr_ratio: float = 0.4685
    kerr_residual: float = 0.007
    kerr: object = None
    kerr_function: bool = True
    kerr_calls: list = field(default_factory=list)
    closure_admitted: bool = True
    # A route for every plan's info to name instead of the one asked for.
    reported_route: str | None = None
    preset_window: float = 60e-15
    device_admissible: bool = True
    preset_changes: dict = field(default_factory=dict)
    model_bytes: int = 1000
    plan_bytes: int = 100
    # Whether the provider takes the setup cache's ``cache`` keyword (newer builds).
    cache_keyword: bool = True
    events: list = field(default_factory=list)
    calls: list = field(default_factory=list)
    responses: list = field(default_factory=list)
    prepared: list = field(default_factory=list)
    prepare_options: list = field(default_factory=list)
    plan_arguments: list = field(default_factory=list)
    preset_requests: list = field(default_factory=list)
    variant_requests: list = field(default_factory=list)
    argon_preset_calls: int = 0
    work_done: int = 0

    DrivenError = FakeDrivenError
    GridResponse = FakeGridResponse
    TotalCurrentResponse = FakeTotalCurrentResponse

    def __post_init__(self):
        self.hacc = FakeHacc(self)

    def closure_for(self, model):
        return isinstance(model.gauge, FakeMixedGauge) and self.closure_admitted

    def route_reported(self, values):
        """Return the shadow route a plan's info names: the one asked for by default."""
        if self.reported_route is not None:
            return self.reported_route
        return values.get("shadow_route", "kernel")

    def third(self, fields, spacing):
        """Return the third order beside a custom ``response`` law: zero.

        A test whose law has a cubic part replaces this with that part.
        """
        return np.zeros_like(fields)

    def build_info(self):
        return self.build

    def unit_scale(self, quantity):
        return SimpleNamespace(si_per_atomic_unit=AU_TIME)

    def RadialBasis(self, edges, orders):  # noqa: N802 - the provider's class name
        return FakeRadialBasis(tuple(edges), tuple(orders))

    def ComplexScaling(self, radius, angle, infinite_order, decay):  # noqa: N802
        return FakeScaling(radius, angle, infinite_order, decay)

    # The SAE surface is present but unused by these tests.
    def _unused(self, *args, **kwargs):
        raise AssertionError("the SAE surface is not used by haCC tests")

    AngularBasis = _unused
    Discretization = _unused
    ResponsePlan = _unused
    SpectralOptions = _unused
    SpectralSetup = _unused
    StateSelection = _unused
    atomic_model = _unused
    solve_preset = _unused


def install(monkeypatch, fake=None):
    """Make ``solprop.driver.tdse`` serve a fake provider in this process; return it."""
    import source_channel  # noqa: PLC0415 - keep tests importable

    fake = FakeHaccProvider() if fake is None else fake
    return source_channel.install(monkeypatch, fake)


def helium_alpha(omega, material="He"):
    """Return optmat helium's per-atom susceptibility in m^3, constant beyond support.

    `material` selects another optmat gas, ``"Ar"`` for the argon TDCIS tests.

    The fake's manufactured responses need a value at every FFT bin; outside optmat's
    declared support the end value is held, which the band rule never compares.
    """
    from solprop.physdata import species  # noqa: PLC0415 - optional for most tests

    susceptibility = species(material).susceptibility
    shortest = susceptibility.wavelength_range[0]
    top = 2 * np.pi * 299792458.0 / shortest
    inside = np.clip(omega, 1e12, top * (1 - 1e-12))
    return np.asarray(susceptibility.susceptibility(inside), dtype=np.complex128)


def cubic_current(fields, spacing, coefficient):
    """Return ``eps0 coefficient d/dt E^3``, the current of a pointwise cubic dipole."""
    from solprop.constants import EPS0  # noqa: PLC0415

    samples = fields.shape[-1]
    omega = 2 * np.pi * np.fft.rfftfreq(samples, spacing)
    cube = np.fft.rfft(fields**3, axis=-1)
    return np.fft.irfft(1j * omega * EPS0 * coefficient * cube, n=samples, axis=-1)


def alpha_law(
    k1, *, phase=0.0, cubic=0.0, lambda5=0.0, leakage=0.0, gamma=None, material="He"
):
    """Return a fake response law whose first order has ``alpha_optmat / k1``.

    ``j1 = IFFT[i omega eps0 conj(alpha) e^{i phase} / k1 FFT[E]]`` is linear in E;
    the total adds an optional cubic ``eps0 (gamma / k3) d/dt E^3`` (given as
    ``cubic = 1 / k3`` times optmat's gamma), a lambda^5 term and a first-order leak.
    """
    from solprop.constants import EPS0  # noqa: PLC0415

    def law(fields, spacing):
        samples = fields.shape[-1]
        omega = 2 * np.pi * np.fft.rfftfreq(samples, spacing)
        alpha = np.conj(helium_alpha(omega, material)) * np.exp(1j * phase) / k1
        spectrum = 1j * omega * EPS0 * alpha * np.fft.rfft(fields, axis=-1)
        first = np.fft.irfft(spectrum, n=samples, axis=-1)
        total = first + leakage * first
        if cubic:
            coefficient = cubic * (5.21e-53 if gamma is None else gamma)
            total = total + cubic_current(fields, spacing, coefficient)
        if lambda5:
            total = total + lambda5 * fields**5
        return first, total

    return law


def plain(value: object) -> Any:
    """Return a JSON-compatible record as plain, untyped containers for assertions."""
    return json.loads(json.dumps(value, allow_nan=False))
