# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The exception and warning hierarchies.

Every error solprop raises is a :class:`SolpropError`, one subclass per layer or concern
(:class:`GridError`, :class:`MaterialError`, :class:`TranslationError`,
:class:`BackendError`, :class:`OutputError`, ...), and every warning it emits is a
:class:`SolpropWarning`, likewise subclassed (:class:`MaterialRangeWarning`,
:class:`GasFlowWarning`, :class:`BoundaryWarning`, ...), so callers can catch or filter
the whole family with one clause and still tell the cases apart. The two signals that
end a run from outside are not errors: :class:`RunTerminated` (SIGTERM) is a
:class:`SystemExit` and :class:`StopRequested` (the run's stop flag) a
:class:`BaseException`. Raise the most specific subclass; never raise a bare
:class:`Exception`, and never return a sentinel where raising is correct.
"""

import functools

__all__ = [
    "AdiabaticTaperWarning",
    "ApertureEdgeWarning",
    "BackendError",
    "BoundaryError",
    "BoundaryWarning",
    "CalibrationError",
    "CalibrationNotice",
    "ChannelEdgeWarning",
    "ChannelSupportWarning",
    "ConvergenceError",
    "CouplingError",
    "CrystalError",
    "DiluteScalingWarning",
    "DriverError",
    "ExecutorError",
    "ExponentBudgetWarning",
    "GasFlowWarning",
    "GeneralModalBasisWarning",
    "GrazingIncidenceWarning",
    "GridError",
    "MaterialError",
    "MaterialRangeWarning",
    "MaterialStatusWarning",
    "ModeError",
    "NoZeroDispersionError",
    "NoiseError",
    "ObliqueInterfaceWarning",
    "OffAxisWarning",
    "OpticsGeometryError",
    "OutputError",
    "OutputRequestError",
    "OutputSpacingWarning",
    "OutputWindowWarning",
    "ParameterPath",
    "PlaneNormalRequiredError",
    "PolarisationError",
    "ProcessingError",
    "PulseError",
    "RadialPlateWarning",
    "RamanTemperatureWarning",
    "ResponseBudgetError",
    "RunTerminated",
    "SampledPeakWarning",
    "SignAmbiguityError",
    "SlitWidthWarning",
    "SolpropError",
    "SolpropWarning",
    "StepperError",
    "StopRequested",
    "SurrogateAreaWarning",
    "TDSEArchiveError",
    "TDSEConsistencyError",
    "TDSEConsistencyWarning",
    "TDSEContinuationWarning",
    "TDSECostWarning",
    "TDSEDomainWarning",
    "TDSEUnqualifiedModelWarning",
    "ToolsError",
    "TranslationError",
    "WindowDelayWarning",
    "WindowShiftWarning",
]


type ParameterPath = str | tuple[str, ...]
"""The parameter an error or warning concerns: a recipe path, or several for a conflict.

A path names a keyword of a route, then ``.name`` for a keyword of an object, ``[i]``
for an element of an array and ``["key"]`` for a key of a mapping, as in
``"pressure"``, ``"pulses[1].energy"`` or ``'plasma["Ar"]'`` (SEP 41 section 5.1).
"""


class SolpropError(Exception):
    """Base class for every error raised by solprop.

    Parameters
    ----------
    *args : object
        The message, as for :class:`Exception`.
    parameter : str or tuple of str or None, optional
        The parameter the error concerns, as a path (:data:`ParameterPath`), or a
        tuple of paths when it is a conflict between them; ``None`` when it concerns
        no single parameter. Set where the interface refuses a value, so a front end
        can put the message next to its field (SEP 41, S10).
    rule : str or None, optional
        The identifier of the combination rule the refusal enforces, where it is one
        (SEP 41, S8); ``None`` otherwise.

    Attributes
    ----------
    parameter : str or tuple of str or None
        As given.
    rule : str or None
        As given.

    Examples
    --------
    >>> from solprop.exceptions import DriverError
    >>> error = DriverError("pressure must be positive", parameter="pressure")
    >>> str(error), error.parameter, error.rule
    ('pressure must be positive', 'pressure', None)
    """

    def __init__(
        self,
        *args: object,
        parameter: ParameterPath | None = None,
        rule: str | None = None,
    ) -> None:
        """Hold the message, and the parameter and rule it concerns."""
        super().__init__(*args)
        self.parameter = parameter
        self.rule = rule


class RunTerminated(SystemExit):
    """A run stopped by SIGTERM, after writing where it stood.

    A scheduler's time limit (Slurm's, for one) sends SIGTERM before it kills the
    process. During a run it raises this at once, or as soon as the step or the save
    being written is complete, so the run's terminal checkpoint and march snapshot are
    written as for any failure and ``resume=True`` continues the run. It is a
    :class:`SystemExit` carrying the conventional exit status ``128 + SIGTERM`` (143),
    so a script that does not catch it ends as a terminated process does.

    Parameters
    ----------
    signal_number : int
        The signal that stopped the run.

    Examples
    --------
    >>> import signal
    >>> from solprop.exceptions import RunTerminated
    >>> error = RunTerminated(signal.SIGTERM)
    >>> error.code, str(error)
    (143, 'terminated by SIGTERM')
    """

    def __init__(self, signal_number: int) -> None:
        """Hold the signal and the exit status it implies."""
        import signal  # noqa: PLC0415 - only for the signal's name

        super().__init__(128 + int(signal_number))
        self.signal_number = int(signal_number)
        self.signal_name = signal.Signals(self.signal_number).name

    def __str__(self) -> str:
        """Return what stopped the run.

        Returns
        -------
        str
            ``"terminated by <signal>"``.
        """
        return f"terminated by {self.signal_name}"


class StopRequested(BaseException):
    """Raised inside a run when its own stop flag is set (SEP 41, S17).

    The run loop writes its state as for SIGTERM, and
    :meth:`solprop.driver.simulation.Simulation.run` returns the output when the flag
    that stopped it is its own: a requested stop is not an error. It derives from
    :class:`BaseException`, as :class:`KeyboardInterrupt` does, so no ``except
    Exception`` on the way swallows it.

    Parameters
    ----------
    flag : solprop.log.StopFlag
        The flag that was set: any object with an ``is_set()`` method.

    Examples
    --------
    >>> import threading
    >>> from solprop._interrupts import poll
    >>> from solprop.exceptions import StopRequested
    >>> flag = threading.Event()
    >>> poll(flag)
    >>> flag.set()
    >>> try:
    ...     poll(flag)
    ... except StopRequested as stop:
    ...     print(stop, stop.flag is flag)
    stopped by the caller's stop flag True
    """

    def __init__(self, flag: object) -> None:
        """Hold the flag that was set."""
        super().__init__("stopped by the caller's stop flag")
        self.flag = flag


class DriverError(SolpropError, ValueError):
    """A run was asked for something the driver cannot execute.

    Almost always a refused argument or combination of arguments, so it is a
    ``ValueError``, as the grid, pulse and noise errors are.
    """


class ExecutorError(SolpropError, RuntimeError):
    """A scan executor, or the machine it runs on, failed while running points.

    The few failures of the environment rather than of the request: a refused memory
    query, a failed batch submission or lease refresh, a scan point interrupted in its
    worker. A refused argument is a :class:`DriverError`.
    """


class BoundaryError(SolpropError, RuntimeError):
    """Light reached the time window's edge beyond what the boundary check allows.

    Raised by the boundary monitor (SEP 21), and for an invalid check.
    """


class GridError(SolpropError, ValueError):
    """A time or frequency grid is inconsistent or unsupported."""


class MaterialError(SolpropError, ValueError):
    """A material, gas or model is unknown or used outside its validity range."""


class CrystalError(SolpropError, ValueError):
    """A crystal medium, orientation or branch structure is invalid or beyond the model.

    Raised by :mod:`solprop.crystal` (SEP 8) for every refusal of a malformed value,
    a refused argument as much as a structure the plane-wave model cannot represent,
    so it is a ``ValueError``, as the material and mode errors are. An argument of
    another type altogether (an object that is not a medium, an orientation or a
    table of branches) may raise ``TypeError`` or ``AttributeError`` instead.
    """


class SignAmbiguityError(CrystalError):
    """A branch field's sign is ambiguous against the anchor's (SEP 8 section 6.3).

    Raised by :func:`~solprop.crystal.gauge.apply_gauge` when, at an admitted sample,
    the signed cosine ``e_j . e_j^a / (|e_j| |e_j^a|)`` between a branch's electric
    field and the anchor's signed one is below the sign bound in magnitude, where the
    rule of a positive dot product would decide the sign by rounding. It names the
    first such sample and branch; the other refusals of the gauge are plain
    :class:`CrystalError`. :func:`~solprop.translate.crystal.branch_tiles` restates it
    with the grid's sample.

    Parameters
    ----------
    message : str
        What was refused and where.
    sample : tuple of int
        The index in the batch or grid that was refused: from
        :func:`~solprop.crystal.gauge.apply_gauge`, the index of the first offending
        sample in the batch it was given, in the order of its leading axes (C order),
        ``()`` for a single sample; from
        :func:`~solprop.translate.crystal.branch_tiles`, the grid's ``(column, bin)``.
    branch : int
        The branch at that sample, 0 (slow) or 1 (fast).
    cosine : float
        The signed cosine there, of magnitude below the sign bound.

    Attributes
    ----------
    sample : tuple of int
        As given.
    branch : int
        As given.
    cosine : float
        As given.
    """

    def __init__(
        self, message: str, *, sample: tuple[int, ...], branch: int, cosine: float
    ) -> None:
        """Carry the offending sample, branch and cosine with the message."""
        super().__init__(message)
        self.sample = sample
        self.branch = branch
        self.cosine = cosine

    def __reduce__(self) -> tuple[object, ...]:
        """Pickle the error with its sample, branch and cosine.

        They are keyword-only, which the default exception pickling (the class
        called with ``args``) would drop, and a refusal in a scan worker crosses a
        process.

        Returns
        -------
        tuple
            The class with the keywords bound, the message and the attributes.
        """
        rebuild = functools.partial(
            type(self), sample=self.sample, branch=self.branch, cosine=self.cosine
        )
        return rebuild, self.args, self.__dict__


class PlaneNormalRequiredError(CrystalError):
    """A biaxial label needs its principal plane named (SEP 8 section 5.4).

    Raised by :func:`~solprop.crystal.labels.label_rule` when the laboratory ``z``
    axis lies along a principal axis of a biaxial medium: two principal axes are then
    normal to ``z``, either plane is principal, and the caller must name the plane's
    normal (``plane_normal_axis``). The other refusals of the rule are plain
    :class:`CrystalError`.

    Parameters
    ----------
    message : str
        What was refused.
    axes : tuple of int
        The two principal axes (1, 2 or 3) normal to ``z``, in increasing order:
        either names a plane the rule accepts.

    Attributes
    ----------
    axes : tuple of int
        As given.
    """

    def __init__(self, message: str, *, axes: tuple[int, int]) -> None:
        """Carry the candidate plane normals with the message."""
        super().__init__(message)
        self.axes = axes

    def __reduce__(self) -> tuple[object, ...]:
        """Pickle the error with its candidate plane normals.

        As :meth:`SignAmbiguityError.__reduce__`: `axes` is keyword-only.

        Returns
        -------
        tuple
            The class with `axes` bound, the message and the attributes.
        """
        return functools.partial(type(self), axes=self.axes), self.args, self.__dict__


class OpticsGeometryError(MaterialError):
    """An optical setting has no forward, non-grazing ray or diffraction order."""


class ModeError(SolpropError, ValueError):
    """A waveguide mode or mode set is invalid."""


class NoZeroDispersionError(ModeError):
    """A zero-dispersion search found no zero of ``beta_2`` in its window."""


class PulseError(SolpropError, ValueError):
    """An input pulse specification is invalid or does not fit the grid."""


class PolarisationError(SolpropError, ValueError):
    """A Jones or Stokes vector, optical element or polarisation angle is invalid."""


class NoiseError(SolpropError, ValueError):
    """A shot-noise request is invalid."""


class TranslationError(SolpropError, ValueError):
    """The translation layer could not build a valid kernel problem."""


class BackendError(SolpropError, RuntimeError):
    """A backend is unavailable, misused or failed during propagation."""


class CalibrationError(BackendError):
    """A machine calibration could not run, read or write its profile (SEP 46)."""


class OutputError(SolpropError, RuntimeError):
    """An output handler could not save, load or resume a run."""


class OutputRequestError(SolpropError, ValueError):
    """An output request was given a value it refuses.

    Raised when a :class:`~solprop.output.snapshots.SnapshotController` or a
    :class:`~solprop.output.tdse_archive.TDSEArchive` is built, so it is a
    ``ValueError``, as the driver's refusals are. A file that cannot be written or
    read later is an :class:`OutputError`.
    """


class TDSEArchiveError(OutputError):
    """A TDSE response archive could not be opened, serialized or written (SEP 20).

    Raised before any provider call when the archive path is refused, and in place
    of the next provider call after a failed write, so a run stops at its last
    optical checkpoint. A provider failure stays the primary error when recording it
    also fails.
    """


class TDSEConsistencyError(MaterialError):
    """A haCC response failed, or could not complete, its weak-field linear check.

    Raised before any propagation call when the per-atom linear susceptibility of the
    atomic model departs from optmat's helium by more than the declared ``refuse``
    bound, or when the check's own extraction is invalid (SEP 20, section 5.4). The
    structured result is attached as ``result`` when one exists.
    """

    result: object | None = None


class ProcessingError(SolpropError, ValueError):
    """A post-processing, plotting or statistics request is invalid.

    Raised for a malformed :class:`~solprop.stats.StatsSpec` too, and for a plane
    selected both by index and by position.
    """


class ConvergenceError(SolpropError, RuntimeError):
    """A numerical procedure did not converge within its budget."""


class CouplingError(SolpropError, ValueError):
    """A field plane, a remap or a launch between simulations is refused (SEP 31)."""


class ResponseBudgetError(ConvergenceError):
    """A run stopped before its end because its source-call budget was spent.

    Raised before a trial that the budget could not pay for, so no step is accepted to
    fit the budget and the run is never marked complete (SEP 13 section 5). The state
    at the last accepted step travels with the error; a file output holds every plane
    reached, from which the run resumes afresh.

    Parameters
    ----------
    message : str
        What stopped and where.
    z : float
        Position of the last accepted step, m.
    field : numpy.ndarray or None
        The state there.
    calls : int
        Source calls charged before the stop.

    Attributes
    ----------
    z : float
        Position of the last accepted step, m.
    field : numpy.ndarray or None
        The state there, ``(n_modes, n_pol, n_omega)``, in the FFT convention.
    calls : int
        Source calls charged before the stop.
    """

    def __init__(self, message: str, *, z: float, field: object, calls: int) -> None:
        """Carry the stop's position, state and spent calls with the message."""
        super().__init__(message)
        self.z = z
        self.field = field
        self.calls = calls


class StepperError(SolpropError, ValueError):
    """A tableau, controller, schedule or landing setting is invalid."""


class ToolsError(SolpropError, ValueError):
    """A design calculation was asked for something it cannot answer."""


class SolpropWarning(UserWarning):
    """Base class for every warning raised by solprop.

    Parameters
    ----------
    *args : object
        The message, as for :class:`Warning`.
    parameter : str or tuple of str or None, optional
        The parameter the warning concerns, as a path (:data:`ParameterPath`);
        ``None`` when it concerns no single parameter (SEP 41, S10). A warning that
        carries one is issued as an instance:
        ``warnings.warn(MaterialRangeWarning(message, parameter="gas"))``.

    Attributes
    ----------
    parameter : str or tuple of str or None
        As given.

    Examples
    --------
    >>> from solprop.exceptions import MaterialRangeWarning
    >>> MaterialRangeWarning("outside the fit", parameter="gas").parameter
    'gas'
    """

    def __init__(self, *args: object, parameter: ParameterPath | None = None) -> None:
        """Hold the message and the parameter it concerns."""
        super().__init__(*args)
        self.parameter = parameter


class MaterialRangeWarning(SolpropWarning):
    """A material model is evaluated outside the validity range of its source."""


class MaterialStatusWarning(SolpropWarning):
    """A resolved material model is flagged provisional or untested by its source."""


class DiluteScalingWarning(SolpropWarning):
    """A gas's dilute-limit index departs from its finite-density law beyond a bound."""


class ExponentBudgetWarning(SolpropWarning):
    """A step the run cannot shrink forms a propagator factor near the overflow limit.

    A replayed schedule's step, or the step floor ``dz_min``, between nine tenths of
    ``log(DBL_MAX)`` and the limit itself (SEP 22 section 4.5): the run completes only
    while its field stays small enough that the factor times it does not overflow.
    """


class GrazingIncidenceWarning(SolpropWarning):
    """A grazing-incidence model is evaluated outside the range it is valid in.

    A spatial spectral bin with an unresolved clamp branch, a coherent wall block near
    its validity limit, or a wall-pair guide (rectangular or slab) past its first-order
    ratios.
    """


class CalibrationNotice(SolpropWarning):
    """The native backend is calibrating itself to this machine (SEP 46 section 6.10).

    Issued once, before a first native run with no profile for its machine, build
    and allocation runs the quick calibration (about 30 s), saying where the result
    goes and how to choose another level or turn it off. Silence it with the standard
    warnings filters, or with ``SOLPROP_CALIBRATION=use``.
    """


class AdiabaticTaperWarning(SolpropWarning):
    """A multimode run on a guide whose modes move along z omits their coupling."""


class ApertureEdgeWarning(SolpropWarning):
    """A wide ``tanh`` aperture edge converges slowly for light at the aperture centre.

    Amplitude-weighted ``tanh`` with ``2 <= r/w < 4`` (SEP 23, open question 10): the
    profile slopes at its centre, so a bright beam there is collected with a lattice
    error near ``1e-5``, where ``rcos`` is flat inside ``r - w``.
    """


class GeneralModalBasisWarning(SolpropWarning):
    """A general modal basis leaves its budget somewhere the run's light can reach."""


class ChannelSupportWarning(SolpropWarning):
    """A modal guide carries a channel over only part of its band (SEP 55).

    Issued when the guide is built, naming each channel that is absent below a limit
    inside the sampled band and the limit, so that a declared channel count is not
    read as that many channels over the whole band.
    """


class ChannelEdgeWarning(SolpropWarning):
    """A run holds much of its energy just above a channel's limit (SEP 55).

    Issued once per channel and run, at the first saved plane where the channel's
    ``edge_energy`` exceeds the statistics' ``edge_threshold`` of the plane's
    ``physical_energy``: light between a channel's cut-off and its limit, or near the
    limit of a weakly guided field, is where the model is least faithful.
    """


class BoundaryWarning(SolpropWarning):
    """The time window's guards or collar hold more of the field than its budget allows.

    Issued by the boundary monitor (SEP 21): at the launch, at the first committed step
    whose guard occupancy exceeds the budget, and at the end of a run whose collar
    removed more than the budget.
    """


class GasFlowWarning(SolpropWarning):
    """A steady-flow gas fill leaves the regime its laminar continuum law describes."""


class RadialPlateWarning(SolpropWarning):
    """A plate on a radial plane does not keep the field axisymmetric.

    Issued by :func:`solprop.coupling.plate_radial.radial_plate` where the error of
    keeping it so, computed from the plane's own light, exceeds the warning level or has
    not converged (SEP 62 section 4.7). The remedy is a Cartesian plane.
    """


class RamanTemperatureWarning(SolpropWarning):
    """Rotational Raman populations are held at one temperature; the gas's varies."""


class SampledPeakWarning(SolpropWarning):
    """A node-maximum plasma statistic is read where no quadrature node is on the axis.

    A field-scale radial rule of few nodes (SEP 19) integrates the source but samples
    the axial peak at its innermost node; the ``on_axis_*`` statistics read the axis.
    """


class ObliqueInterfaceWarning(SolpropWarning):
    """The normal-incidence coefficient of an interface is applied to steep light.

    Issued by :class:`solprop.coupling.elements.PlanarInterface` with its default model
    where that coefficient's error, estimated from the energies of the s and p parts of
    every plane wave, exceeds 1 % of the incident energy (SEP 62 section 4.4). A plane
    that would, besides, leave with more energy than it brought is refused instead. The
    remedy is ``model="fresnel"``, on a Cartesian or line grid. Where most of
    that error comes from light that is evanescent in the first medium, to which the
    coefficient gives energy in the second, the remedy is to remove that light first.
    """


class OutputSpacingWarning(SolpropWarning):
    """The output grid of a gap is too coarse for the angle of the light on it.

    Issued by :class:`solprop.coupling.elements.FreeSpace` with an angular `output`
    where more than 1e-4 of the energy lies in waves that the output's spacing cannot
    hold. The field at the output's nodes is right, but those waves are read at another
    angle there, and by everything after it. The remedy is a finer output.
    """


class OffAxisWarning(SolpropWarning):
    """A lens, aperture, mask or guide on the path axis meets a beam that lies off it.

    Issued by :func:`solprop.coupling.transport`, at most once for each element, where
    the beam's centroid is more than a tenth of its rms radius from the axis and the
    element has no stated centre (SEP 62 section 5.5). The remedies are to bring the
    beam back onto the axis, or to state the element's centre. The message's figures are
    along the plane's own axes, which a mirror turns with the beam.
    :func:`solprop.coupling.coupler.couple` issues it, by the same limit, where a
    guide's port takes a plane that holds the beam's displacement
    (:attr:`solprop.coupling.plane.PlaneGeometry.held`).
    """


class OutputWindowWarning(SolpropWarning):
    """Part of the light a gap carries falls outside its output plane.

    Issued by a :class:`solprop.coupling.elements.FreeSpace` with a Fresnel output where
    more than 1 % of the energy that arrives lies beyond the edges of that plane. It is
    booked as removed, and the message says where the light is (SEP 62 section 5.5).
    """


class SlitWidthWarning(SolpropWarning):
    """A slit on a transverse grid passes more or less light than the one asked for.

    A hard slit keeps whole nodes, so its width is their number times the spacing. A
    soft one narrower than about two spacings, or with a much sharper edge than one, is
    not resolved. Issued by :class:`solprop.coupling.elements.Aperture` where the width,
    or the light a soft slit passes, is more than 5 % off (SEP 62 section 5.5).
    """


class SurrogateAreaWarning(SolpropWarning):
    """A scalar model takes a provider channel's area at a frequency nobody chose."""


class TDSECostWarning(SolpropWarning):
    """A TDSE response runs on a many-node radial rule: each node is one atom a call."""


class TDSEDomainWarning(SolpropWarning):
    """A haCC preset is used beyond its qualifying duration, intensity or carrier."""


class TDSEConsistencyWarning(SolpropWarning):
    """A haCC weak-field linear check warned, or was skipped at the caller's request."""


class TDSEContinuationWarning(SolpropWarning):
    """A continued TDSE source's window ends before ionisation has (SEP 60)."""


class TDSEUnqualifiedModelWarning(SolpropWarning):
    """A custom haCC basis has no qualified accuracy, or lacks the current closure."""


class WindowDelayWarning(SolpropWarning):
    """Part of a transported beam is delayed past the end of the time window.

    Light at an angle arrives later than light along the axis, by more than the one
    delay a :class:`solprop.coupling.elements.FreeSpace` removes from the whole field;
    and the two modes of a birefringent :class:`solprop.coupling.plate.LinearPlate`
    arrive apart. Issued where a gap or a plate moves more than 1e-6 of the energy out
    of the time window, given the light's duration and place in the window at its input,
    so that it appears at a wrong time (SEP 62 sections 4.7 and 5.5). The remedy is a
    longer window or, if all the light is late together, its arrival as the delay to
    remove: a gap's ``frame_delay`` or a plate's ``reference``, in seconds.
    """


class WindowShiftWarning(SolpropWarning):
    """Part of a transported beam is moved sideways past the edge of the space window.

    The counterpart in space of :class:`WindowDelayWarning`. A tilted or birefringent
    plate moves each plane wave by its own distance, and light moved past an edge comes
    back in at the other side (counted as in SEP 62 section 4.7). Issued where a plate
    does so with more than 1e-4 of the energy. The remedy is a wider window.
    """
