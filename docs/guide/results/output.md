# Output: what a run leaves behind

Save the field, its diagnostics and the configuration together. Small runs can
stay in memory; longer runs can write planes to HDF5 as they are produced.
[Accessing a run](run-access.md) gives the common workflow. Use
[processing](processing.md) for physical spectra and pulse metrics, and
[plotting](plotting.md) for figures.

This chapter describes storage and field conventions. [Provenance](provenance.md)
explains the recorded model and materials; [resuming](resuming.md) explains
compatibility and checkpoints. Retain the file and its source script when a
result needs to be reproduced.

A modal file stores **true-power** amplitudes $b = \sqrt{\operatorname{Re} n_{\rm eff}}\,a$,
where $a$ is the backend's vacuum-normalised internal amplitude, and marks the `field`
dataset with `power_convention = "poynting"`. A resume divides the stored plane by the
same square root before loading it into the backend, and the stored noise realisation is
the true-power draw. See [power and intensity](power-and-intensity.md) for the
definitions and for how this amplitude's squared modulus differs from the flux of a
broadband pulse.

The run record of a capillary run carries that weight, so
{py:func}`solprop.processing.mixtures.get_power_weight` needs nothing but the file. It
is stored **factored** — a few frequency-resolved terms and one short basis row per
plane, whose product is bit for bit the translation's own evaluation — because the
record is serialised into the hashed JSON configuration, where one state-sized array
per plane would come to 26 MB for 201 planes of four modes on 2049 bins.


## Two handlers, one protocol

{py:class}`~solprop.output.memory.MemoryOutput` keeps everything in RAM. It is the
handler for fast, small problems and for the members of a scan, where a file per run
costs more than the run. Its plane-indexed arrays are allocated once, for the planes the
run will save, and grow by doubling only if it saves more, so a hundred planes cost one
allocation rather than a hundred copies. That store is part of the
[run's memory](../performance/resources.md#memory); a file output holds none of it.

```{note}
For a run that records statistics between the save planes,
{py:meth}`~solprop.output.memory.MemoryOutput.planes` raises
{py:class}`~solprop.exceptions.OutputError` ("step statistics columns must have equal
row counts"): a column created when the first plane carrying rows arrives is short by
the planes saved before it. Read such a run through its accessors
(`output["field"]`, `output["step_stats/<name>"]`) instead.
```

{py:class}`~solprop.output.hdf5.HDF5Output` streams to one file, **opened once and kept
open** between snapshot transactions. Datasets are chunked one plane at a time and extendable along
`n_z`, so the writer never holds more than the current plane and a reader can pull one
plane out without touching the rest. They are created at the first save for every plane
the run will save, and the file's `n_saved` attribute counts the planes written (below).

The run loop tells either store how many planes to expect with
{py:meth}`~solprop.output.store.PlaneStore.reserve`; a handler driven by hand works
without it, growing as it goes.

Both are {py:class}`~solprop.output.store.PlaneStore` subclasses, and everything that
must not differ between them lives in that base class: the conversion applied on save,
the metadata overwrite rule, the accessor keys, the step-history layout, and the check
that every plane fits the layout the first one fixed (the field's shape, the statistic
names, whether a noise phase travels with it), refused by name in either handler. That is
what makes the two store a run *bitwise identically*, which is a test, and what makes
{py:meth}`~solprop.output.memory.MemoryOutput.to_file` able to write exactly the file the
other handler would have written.

A driver uses a handler like this (the entry points of [running](../setup/running.md) do it for
you when given `output=` a path or a handler):

```{code-block} python
from solprop.output import HDF5Output, MemoryOutput

handler = HDF5Output("run.h5", compression="lzf")
handler.open(metadata)          # once, at the start of the run
for plane in driver.run():      # a SavedPlane per save position
    handler.save(plane)
handler.close()                 # idempotent
```

## Statistics-only planes: which planes keep their field

A run that is wanted as spectra and diagnostics need not store a field at every plane.
`SimulationSettings(fields=..., field_planes=...)`
([SEP 22](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0022-memory-lean-spatial-execution.md)) chooses, with the
vocabulary {py:func}`~solprop.driver.scan.run_scan` already uses:

| `fields` | what each saved plane keeps |
|---|---|
| `"all"` (the default) | its field, its noise phase, its statistics and its step history |
| `"planes"` | the field on the saved planes `field_planes` names (the entrance is 0, negative indices count from the end), and the statistics and step history on every plane |
| `"none"` | the statistics and step history alone |

A run is **homogeneous**: it keeps its fields by one rule, declared to the output before
its first plane ({py:meth}`~solprop.output.store.PlaneStore.retain`), and a plane that
breaks it is refused by name. A plane without its field is not copied, converted or
stored, and an in-memory output allocates no field block for it: a statistics-only run
holds its statistics. The march is unchanged — the statistics are computed from
the live state either way — so a statistics-only run's numbers are those of the same run
keeping every field. A plane that keeps no field is observed without one: nothing
crosses from the backend (on a device, no copy is made) and nothing scans the field for
finiteness, so a diverged run is caught by the step loop and its statistics.
`fields="planes"` is refused beside `step_planes`, whose plane count is not known in
advance.

`LowStorageRungeKutta()` accepts each step in place, so it has no state to checkpoint for a
step abandoned in flight. That step leaves no checkpoint: the execution record
says `failed` and why, and a file whose last plane kept no field cannot be resumed from
there (`resume=True` refuses it by name), while one that kept its field resumes from that
plane. A stop between steps checkpoints as ever. How a step comes to be abandoned depends
on the backend:

- On the native backend, only an exception inside the engine can do it, since a signal
  waits for the step.
- On `numpy_ref`, a Python interrupt can land inside a step as well.
- A killed process writes nothing.

To keep a resumable state, keep the field at some planes with `fields="planes"`.

`fields` is outside the configuration hash, like
`resume_history`: it changes what is kept, not what is computed, and it may be changed
after the simulation is translated.

```{code-block} python
import dataclasses

simulation.settings = dataclasses.replace(simulation.settings, fields="none")
output = simulation.run()
output["stats/on_axis_spectrum"]        # every plane's statistics, as with every field kept
output["field_planes"]                  # the saved planes that kept a field: none
```

Reading a field that was not kept is refused, naming the run's `fields`:
`output["field"]`, `output["noise_phase"]` and
{py:meth}`~solprop.output.store.PlaneStore.fields` need every plane's field and answer
only for an `"all"` run; {py:meth}`~solprop.output.store.PlaneStore.plane_field` reads
one saved plane's field and works for any plane that kept one; `output["field_planes"]`
lists them. `plane_field` is part of the {py:class}`~solprop.output.store.Output`
protocol, and {py:mod}`solprop.processing` reads one plane through it, so a processing
function asked for a kept plane works and one asked for another plane is refused by name. {py:meth}`~solprop.output.memory.MemoryOutput.planes` returns
`field=None` where no field was kept. A run that stops on an error or a signal still
writes its terminal checkpoint **with** the field ([resuming](resuming.md)).

A handler of your own takes field-free planes by declaring
{py:class}`~solprop.output.store.RetainingOutput`, one method beside the
{py:class}`~solprop.output.store.Output` protocol; a run that keeps fewer than every field
refuses a handler without it, by name. To reduce each plane and keep nothing, no class is
needed: {py:class}`~solprop.output.callback.CallbackOutput` is built from a callable
([a scan that reduces each plane](../setup/running.md#a-scan-that-reduces-each-plane)).

```{code-block} python
class Energies:
    """Keep each plane's energy, for fields="none" and stats=StatsSpec(names=("energy",))."""

    def retain(self, retention, field_shape):
        # Once per run: after open (and reserve, if it has one), before any save, and
        # for fields="all" too. Its rule is resolved against the run's planes.
        if self.energies and retention != self.rule:
            raise OutputError("these planes were saved under another field rule")
        self.rule = retention

    def save(self, plane):
        # On a plane that keeps no field, plane.field and plane.noise_phase are None.
        self.energies.append(plane.stats["energy"])

    ...  # the rest of the Output protocol
```

`retain` is given a {py:class}`~solprop.output.store.FieldRetention` whose indices are
already counted from the entrance, and the shape `(n_modes, n_pol, n_omega)` of the state,
known even when no plane will carry a field. A handler already holding planes
under a different rule raises {py:class}`~solprop.exceptions.OutputError`, as a resumed
store does.

## What goes in, and in which convention

A {py:class}`~solprop.output.records.SavedPlane` is what a driver hands over: the position
`z`, the field there as `(n_modes, n_pol, n_omega)` in the **internal** FFT convention
(or `None` on a plane that keeps no field), the statistics evaluated at that plane, the
step history since the previous plane, and the accumulated noise phase when a noise
model is running and the plane keeps its field.

A plane's arrays are read-only. A run gives its handler the backend's own observation
rather than a copy of it, and nothing writes to that again, so a handler
that reduces each plane to a few numbers and drops it costs one field volume on the host at
that plane, the one the observation already crossed with, and a handler may equally keep
`plane.field` for as long as it likes. A `SavedPlane` you construct yourself copies what it
is given. On a free-space run the boundary check reads the transverse edge at that plane too:
`native` does it where the state lives, and `numpy_ref` on its host copy, which
[costs more](../setup/running.md#many-inputs-one-backend-the-runner) than the plane does.

The handler converts the field on the way out, because the file is where the internal
FFT convention meets the user's optics convention: stored spectra go through
{py:func}`~solprop.fourier.spectrum_to_optics`, which conjugates *and* moves the phase
origin to the centre of the time window, so that

$$ \tilde E_{\text{optics},k} = (-1)^k\,\overline{\tilde E_k} $$

and a stored spectral phase uses the declared optics convention and time origin.
An ordinary intensity spectrometer does not itself measure that phase. The `field` dataset
and the file itself carry the attribute `spectral_convention = "optics"` to say so.
{py:meth}`~solprop.output.store.PlaneStore.fields` with `convention="fft"` converts
back, to the form a backend works in.

A run makes that conversion only once per kept plane, and where the field is kept. Rather
than handing a store a plane with its field and having the store convert it into a second
volume, the run's session converts the field straight into the stored form, into the room
the store gives it ({py:meth}`~solprop.output.store.PlaneStore.field_destination`):
`MemoryOutput`'s own row for the plane, so the field is written once, where it stays, or a
new array that `HDF5Output` writes into the plane's chunk without a copy. The store then
takes the plane with
{py:meth}`~solprop.output.store.PlaneStore.save_exported`, its field beside it as a
{py:class}`~solprop.output.records.StoredField`. What is stored is bit for bit what
{py:meth}`~solprop.output.store.PlaneStore.save` stores for the same field. A store
subclass that overrides `save` is still given every plane, with its field in the internal
convention, through its `save`
({py:attr}`~solprop.output.store.PlaneStore.takes_exports`); so is any output that is not
a `PlaneStore`.

Two things stay internal, and are marked so rather than converted: the **noise
realisation** in {py:class}`~solprop.output.records.NoiseRecord` and the per-plane
**noise phase**. Neither is a user-facing spectrum — they are the object the stepper adds
at every stage and the phase that advances it (see [noise](../media/noise.md)) — and
conjugating them would make them disagree with the state they have to be added to.

```{note}
Energies, spectral densities, masks and windows are convention-free: they depend on
$|\tilde E|^2$ only. Only an absolute spectral phase distinguishes the two conventions,
and that is exactly what the boundary exists to get right.
```

## The metadata overwrite rule

Metadata is written once.
{py:func}`~solprop.output.metadata.resolve_metadata_write` is the single rule both handlers
obey: a second record describing the same run — the same configuration hash — is a no-op;
one describing a different run raises and names what changed; `force=True` replaces it
and logs a warning.

## What is on disk

For a modal run:

```
/                       attrs: schema_version, spectral_convention, field_layout,
                               configuration_hash, simulation_kind, grid_kind, created,
                               n_saved, fields, field_shape
/meta/json              the whole RunMetadata as one UTF-8 JSON string
/meta/arrays/<name>     each large array of the record, by digest, dtype and shape
/meta/outcome           status, call ledgers, execution provenance, machine and resources (JSON)
/meta/annotations/<name>  optional post-run annotations, one JSON string each
/z                      (n_z,)                              plane positions, m
/field                  (n_z, n_modes, n_pol, n_omega)      complex, optics convention
/noise_phase            (n_z, n_modes, n_pol, n_omega)      rad, FFT convention
/field_planes           (n_kept,)                           fields="planes" only
/stats/<name>           (n_z, ...)                          one dataset per statistic
/step_history/counts    (n_z,)                              attempts belonging to each plane
/step_history/z         (n_attempts,)                       every attempt of the run,
/step_history/h              "                              concatenated in order
/step_history/norm           "
/step_history/accepted       "
/step_history/wall_time      "
/step_stats/counts      (n_z,)                              rows belonging to each plane
/step_stats/z           (n_rows,)                           every row of the run,
/step_stats/step             "                              concatenated in order
/step_stats/<name>      (n_rows, ...)                       one dataset per statistic
/terminal_checkpoint/  optional; attrs: z, next_save_index, landed
  field                 (n_modes, n_pol, n_omega)           complex, optics convention
  stats/<name>          already available terminal statistics
  step_history/<column> attempts since the last regular save
  step_stats/<name>     already available periodic statistics
/march_snapshot/       optional; attrs: z (NaN while being written), method, order,
                       rejections, last_rejected, proposal, identities (JSON)
  state                 (n_modes, n_pol, n_omega)           the accepted state, internal
  positions, slots      (n_entries,)                        the history's entries
  rows/<name>           (n_slots, ...)                      the engine's rows
```

**Field retention.** The root attribute `fields` is the run's rule and `field_shape`
the shape of one plane's field, stored or not. A `"planes"` run's `field` and
`noise_phase` hold exactly the kept planes, in order, one row each, and `field_planes`
lists their saved-plane indices; a `"none"` run has neither dataset.

**The saved-plane count.** The plane-indexed datasets (`z`, `field`, `noise_phase`,
`stats/*` and the two `counts`) are created for every plane the run will save, and the
step-history and between-planes columns grow by doubling; a run that saves more planes
than planned grows the plane-indexed ones by doubling too. The root attribute `n_saved`
is the number of planes actually written. Each plane's data is written and flushed
first and the count raised last, so the count never includes a plane that a stop cut off
part-way. The attempts and rows belonging to the counted planes are the sums of
`step_history/counts` and `step_stats/counts` over them, so the one count fixes every
column. Every reader, {py:func}`~solprop.output.hdf5.read_resume_state` and a handler continuing
the file use only what is counted, and a clean close trims every dataset to it, so a
finished file holds no unused rows and its datasets' extents are exactly the counts.
Read a file through {py:func}`~solprop.output.hdf5.open_file`, not
`h5py` directly, if it may be one a hard stop left behind.

**What a hard stop can do.** The count is kept consistent, but the file is not made
crash-proof. A flush hands HDF5's buffers to the operating system without syncing them
to disk, and the file is not opened in HDF5's single-writer/multiple-reader (SWMR) mode.
HDF5 therefore does not promise that a file stopped hard — by a SIGKILL, an
out-of-memory kill or a lost node — while it was writing, part-way through a plane or
while a dataset grew, can be opened at all; a lost node or a power cut can also lose
writes the operating system had not yet made. For a copy that a hard stop cannot damage,
request [periodic snapshots](#periodic-snapshots-while-computing) with `snapshots=` (an
HDF5 run with `fields="all"`): each copies the closed files, syncs the copies to disk
and records their checksums, and
{py:func}`~solprop.output.snapshots.restore_snapshot` turns a verified one into working
files to resume. A scan's collected file has the same exposure on the `Local` and `Pool`
executors, which hold each completed point only in that file and take no snapshots; a
`Queue` or `Slurm` scan also keeps each point's artifact in the queue, synced to disk
before it is published, and `python -m solprop.scan collect` can write a collected
file from them again ([durable queues](../workflows/scans.md#durable-queues-and-slurm)).

The march snapshot is the Adams march's state at the last saved plane or terminal
checkpoint, rewritten in place at each one (`SimulationSettings.resume_history`). It is
outside the record and the configuration hash: it says where the march stood, not what
was computed, and a resume uses it only at its own position, with the same method and
on an engine that can load it, starting the history afresh otherwise.

A spatial run stores its field on its own transverse axes, described by the `spatial`
part of the record ([free-space propagation](../free-space/model.md)).

The identifying scalars are root attributes, where a reader looks for them first; the
whole record is a *dataset* rather than an attribute because HDF5 caps an attribute in
the object header at 64 kB, and a serialised configuration — a capillary with a
tabulated cladding glass, a stored noise realisation — goes past that.

Compression is `None`, `"gzip"` (with a level, `compression_opts`) or `"lzf"`: the
filters h5py ships, so a file opens with any h5py installation and needs no filter plugin
([dependencies.md](../../dev/dependencies.md)).

Both handlers answer the same accessor keys:

```{code-block} python
handler["field"]                  # (n_z, n_modes, n_pol, n_omega), optics convention;
                                  # refused unless the run kept every field
handler.plane_field(-1)           # one saved plane's field, if that plane kept one
handler["field_planes"]           # the saved planes that kept a field
handler["z"]                      # (n_z,)
handler.stat_names                # the statistics stored, sorted
handler["noise_phase"]            # (n_z, n_modes, n_pol, n_omega), rad, FFT convention,
                                  # only when the run carried a noise model
handler["stats/energy"]           # (n_z, n_modes, n_pol)
handler["step_history/norm"]      # every attempt, concatenated
handler.step_stat_names           # the statistics recorded between planes, sorted
handler["step_stats/energy"]      # (n_rows, n_modes, n_pol); empty without a channel
handler.fields(convention="fft")  # the internal arrays, exactly as they went in
```

### A crystal run's record

A χ⁽²⁾ crystal run (SEP 8) writes `simulation_kind = "crystal"`. Its `field` holds the
equal-flux amplitudes of the two forward branches in V/m, one transverse column per
mode index, in the optics convention (`spectral_convention = "optics"`, as on every
route): bin `k` holds `(-1)^k` times the conjugate of the kernel's DFT sample, and
column `c` holds the physical transverse wavevector `q_c`. A crystal file says so in its
root attributes: `field_units = "V/m"`, `field_convention` (the sentence above),
`transverse_spectral_axis` (the physical `q_x, q_y` of each column, `x` fastest, then
the branch, slow before fast; the kernel grid's wavenumber axes are `-q`) and
`transverse_measure`: `"per_unit_area"` on the plane wave (energies in J/m²),
`"per_unit_width"` on a line (J/m) and `"area"` on a Cartesian grid (J). Its
run record has no `spatial` entry; it has a `crystal` one
({py:func}`~solprop.driver.crystal_record.crystal_record`), which is also written as the
group `/crystal`, one dataset per entry, each with `units` and `description` attributes,
so that `h5py` alone reads it:

```
/crystal/               attrs: description
  field_map             (n_columns, 3, 2, n_omega)   1      the gauged branch field map
  admitted              (n_columns, n_omega)         1      the sample mask
  k_z                   (n_columns, 2, n_omega)      rad/m  the branches' axial wavenumbers
  q, column_weight, product_box, space               the transverse grid and its columns
  active, omega_active, principal_permittivity, rotation    the permittivity the run used
  medium/, frame/, label_rule/, thresholds/          the crystal, frame, labels, thresholds
  beta1, anchor_bin, gauge_rule, ...                 the frame's delay, the gauge
  longitudinal_feedback_n2  (2,)                     m^2/W  the omitted 2 omega self-phase's estimate
  synthesis/            omega, n_t, dt, t_first, t_origin, x, y, recipe
                        (and omega0, carrier_sign on an envelope grid)
  carrier/              an envelope grid's requested and used carrier (below)
  handed_over           whether the launch has a field plane, exempt from product_box
  launch/               the energy account of each launch member (below)
```

The laboratory field of a stored column is `E = F_E a`. `F_E` is real, so this holds in
the stored optics convention as in the kernel's. The map is what the run used, stored
rather than rebuilt, so that the file is read without the solver. It costs 48 bytes per
transverse-spectral sample (three components of two branches, float64), however many
planes are saved: about one and a half saved planes. A map above the record's inline
limit, as on a line or a Cartesian grid of any useful size, is held once per file (see
below). A smaller one, such as the plane wave's, is held twice: in the record's text and
in its dataset.

`/crystal/synthesis` holds what forms the laboratory field `E(r, t)` at the transverse
nodes from a saved plane `A`, with `h5py` and `numpy` alone, and its `recipe` states the
steps:

1. `a = (-1)^k conj(A)` is the kernel's spectrum. Its phase origin is the first time
   sample, `t_first = -(n_t / 2) dt`; the stored spectrum's is the window centre,
   `t_origin = 0`.
2. `E_c = F_E a` per column `c`, laboratory components `x, y, z`.
3. At the node `r = (x[m_x], y[m_y])`, the field is
   `(1 / n_columns) sum_c E_c exp(-i q_c . (r - r_0))`, with `r_0 = (x[0], y[0])` and
   the columns `x` fastest. The node spacing is `dx = 2 pi / (n_x dq_x)`, and the same
   in `y`. On the plane wave the one column is the field.
4. `numpy.fft.irfft` over `n_t` gives `E(r, t_n)` in V/m at `t_n = t_first + n dt`. Here
   `t` is the time in the frame moving at `beta1`.

The kernel's plane wave is `exp(i(omega t - q . r - k_z z))`, and the optics
convention's is its conjugate.

On an envelope grid the stored bins are those of one complex envelope about the carrier
`omega0`, in FFT order, `omega[k] = omega0 + p_k domega` with the offsets
`p_k = 0, 1, ..., n_t/2 - 1, -n_t/2, ..., -1` and `domega = 2 pi / (n_t dt)`, and
`n_omega = n_t`. Steps 1 to 3 are the same; step 4 becomes
`E(r, t_n) = Re(numpy.fft.ifft(E(r))[n] exp(1j omega0 t_n))`, the full sum over every
bin with weight 1, at `t_n = (n - n_t/2) dt`, with `carrier_sign = +1` the sign of the
kernel's carrier. A unit tone `cos((omega0 + p domega) t)` is stored as `n_t`. The run
moved its carrier onto the frequency lattice before it started
([envelope grids](../free-space/crystals.md#envelope-grids)), and `/crystal/carrier`
records the move: `requested_reference_wavelength` (m, the reference wavelength of the
grid the run was built from), `reference_wavelength` (m, the carrier used), `shift`
(rad/s, used less requested) and `bin` (the used carrier's bin on the lattice
`2 pi / (n_t dt)`). A run built on a grid already on the lattice, such as one read back
from a file, records that grid's carrier with a shift of 0. The group is not in the
configuration hash, which holds the grid the run used and the frame as requested.
{py:func}`~solprop.processing.crystal.requested_frame_wavelength` reads `frame/wavelength`,
the frame the run was built with, which a rebuild from the file's grid passes as its
frame; it refuses a direct frame.

With solprop, {py:mod}`solprop.processing.crystal` reads the file:
{py:func}`~solprop.processing.crystal.crystal_field_map` returns the stored map, whatever
gauge rule made it; {py:func}`~solprop.processing.crystal.branch_amplitudes` and
{py:func}`~solprop.processing.crystal.laboratory_field` return the amplitudes and
`E_c = F_E A` of the saved plane nearest a position, in the optics convention unless the
kernel's is asked for; {py:func}`~solprop.processing.crystal.rebuilt_field_map`
rebuilds the map from the recorded permittivity, rotation, thresholds and anchor bin, as
a check, and refuses a gauge rule other than its own by name; and
{py:func}`~solprop.processing.crystal.crystal_statistic` returns a stored statistic
against `z`. As every reader does, they read the saved plane nearest the position asked
for ({py:func}`~solprop.processing.fields.nearest_plane` names it), the first or the
last for a position outside the saved planes; a position that is not finite is refused.
Besides these, `grid_of`, `nearest_plane` and `layout` read a crystal file, and so do
{py:func}`~solprop.processing.crystal_exit.crystal_exit` and
{py:func}`~solprop.processing.planes.field_plane` with `exit=`, which give the field
[outside the crystal](../free-space/crystals.md#the-field-outside-the-crystal) and take only
a position that was saved. Every other processing and plotting reader refuses it by name and
says why: most read modal or spatial columns, which a crystal file does not hold; the plot of
statistics reads them in the units of modal and spatial runs. A file's capability statement
names the readers it admits, `solprop.capabilities.output(handler).admitted_readers` on a
crystal file. A live view of
a running crystal run (an `observe_plane` reporter) reads the plane's `z`, `stats` and
`stored()`; its field and spectrum readers refuse when called, and the observer is then
detached with a warning while the run continues. Setting up and reading a crystal run is
on [its own page](../free-space/crystals.md).

`/crystal/launch` holds what became of each launch member's energy, one row per member in
the launch's order ([the account](../free-space/faces-and-plates.md#which-energy-each-account-reports)):

| dataset | shape | meaning |
|---|---|---|
| `kind` | `(n_members,)` | what the member is, as text: `branch` or `fields` for a beam launched inside, `external` for one from outside, `sampled branches` or `sampled fields`, `plane` for a field plane of an earlier stage |
| `crossed` | `(n_members,)` | whether the member came from outside, through the entrance face |
| `given` | `(n_members,)` | its energy as given: in front of the face for one that crossed it, in the crystal for the others |
| `reflected` | `(n_members,)` | the energy the face reflected |
| `launched` | `(n_members, 2, n_omega)` | its energy in the crystal per branch (slow, fast) and bin, the member alone |
| `component_energy` | `(n_members,)` | the energy in front of the face as $E_x$ and $E_y$ alone give it; NaN for a member that did not cross |
| `removed_share` | `(n_members,)` | the share of the member that the run does not hold; for a sum of pulses the largest of their own shares |
| `cut` | `(n_members,)` | the energy of a field plane that the sample mask cut; NaN for other members |
| `outside_box` | `(n_members,)` | the share of a field plane launched outside `product_box`; NaN for other members |

The energies are in the run's own unit, which `/crystal/kind` settles (J/m² on the plane
wave, J/m on a line, J on a Cartesian grid): their `units` attribute lists the three. The
wave normals inside are in the construction report, not in the file. The entrance face's
model and outside medium are in the run's configuration, under `entrance`. The group
follows from the launch and the entrance, so it is not in the configuration hash, and a
file written before it was recorded is read without it.

The energy against `z` is a statistic the run was asked for (`energy`, the two branches
together, or `branch_energy`, each branch's):

```{code-block} python
from solprop.processing.crystal import crystal_statistic

z, energy = crystal_statistic(handler, "energy")   # the same as handler["stats/energy"]
                                                   # against handler["z"]
```

Its units are the file's `transverse_measure`: J/m² on the plane wave, J/m on a line
(per metre of `y`), J on a Cartesian grid; the other integrals over the transverse
plane, such as the spectra, are per unit area and per metre in the same way.

solprop reads the crystal record from `meta/json`, as it reads every run record; the
`/crystal` group mirrors it for `h5py` alone. The readers compare the two copies of
what they rely on, the gauge rule and the anchor bin for the rebuild and, on the plane
wave, the map, and refuse a file on which they differ: such a file was altered after the
run wrote it.

The map, the mask and the wavenumbers are stored with the run record. When an array is
larger than the record's inline limit (`RECORD_ARRAY_LIMIT`, 4096 values), it is stored
beside the record in `/meta/arrays/<name>` and linked from `/crystal`, so it is held
once. That is the case on a line or a Cartesian grid of any useful size. A smaller one,
such as the plane wave's map, is written into the record's text and as its `/crystal`
dataset as well.

The configuration hash keys on what the caller asked for and on the exact inputs:

- the kind and the grids;
- the permittivity at the active frequencies, the orientation, the medium and its
  laboratory tensor;
- the frame as requested;
- the thresholds, the gauge rule and its anchor;
- the rates, and the frequency of the feedback estimate.

It leaves out what the solver derives: the map, the mask, the wavenumbers, the frame's
group delay `beta1`, the label direction and the feedback index. It also leaves out the
texts of refusals, the mask-share warning level, which changes what a run reports and
not what it computes, and `synthesis`. A resume on a build whose eigensolver rounds the
last bit differently is therefore not refused.

An entry that cannot be formed is an empty dataset whose description says why. A text
entry's empty dataset is of strings, and a number's is float64. The cases are:

- the estimate of the omitted 2ω self-phase (the longitudinal part plus the
  backward-harmonic cascade), when its second harmonic lies outside a model's range
  (`longitudinal_feedback_refused`);
- the labels of a medium that has none (`label_rule/refused`);
- the mask-share warning level of a run that asked for none.

### The recipe a run was built from

A run built from a [recipe](../setup/recipes.md) writes a top-level `recipe` group at
its first start, once, and never rewrites it:

```
/recipe                 attrs: format, authored_sha256, resolved_sha256
/recipe/authored        the recipe's text as loaded, or its canonical TOML if edited
/recipe/resolved        the recipe that rebuilds the run (TOML)
/recipe/files/<name>    each data file the recipe refers to, under a generated name,
                        with its path and sha256 as attributes; embedded up to 16 MiB
                        in all, empty beyond (path and hash only)
```

The **resolved** recipe is what rebuilds the run: the authored keys, the noise seed that
was drawn, each keyword written back only where its value gives the same record (`rtol`,
`atol`, `dz_max`, the integrator, the statistics, the save planes, the capillary's
temperature, plasma, third harmonic and Raman switches, and the defaults of
`loss_scale` and `model`), and `[execution]` as the run started. The group is provenance outside the run
record and its hash: a file without it is a file from a script, a reader that does not
know it ignores it, and a later session of the file, from a script or from an edited
recipe, leaves it as it is and is recorded in its own execution record.
`handler.recipe` reads it (`RecipeRecord`).

### What a file can give

{py:func}`solprop.capabilities.output` says, for a path or an opened handler, what a
reader may offer: the file's basis (`modal`, `general_modal` or `spatial`); whether its
power, energy, spectral density and field are **physical fluxes** (an orthogonal modal
basis) or **coordinate quantities** (a general modal basis, whose physical energy is
`physical_energy`), in W, J, J s/rad and √W. A spatial file states only its field, a
coordinate quantity per transverse column in the run's stored unit (V m radially, V/m
on a Cartesian or line grid, √(W/m) per y frequency on a planar one): the readers of
its power, energy and spectral density read the columns as modes and refuse it, and
the beam's flux is a [spatial functional](../free-space/flux.md#using-the-measure).
It also says which saved planes keep their field and which only their statistics;
which of the basis-dependent accessors and compression its readers refuse, with the
refusal they give, read from the same gates (a spatial file admits `energy`, whose
statistic is the beam's physical energy); in `refused_readers`, which processing and
plotting readers refuse it (on a spatial file every reader that would read its
columns as modes, such as `get_power`); what a general modal reconstruction needs
that the file only identifies (the guide and the reference tables); whether it
records a recipe; and, for a path, its [resumability](resuming.md#what-a-file-allows).

### The writer-lock sidecar

Each HDF5 output keeps a file beside it, `run.h5.writer.lock` for `run.h5`, and so does a
TDSE archive and a snapshot store. A writer holds an advisory lock on it while it owns
the file: optical writes, the annotations written to a closed file, archive writes and
snapshot publication all take it, and a second writer fails at once instead of
interleaving with the first. The sidecar **persists by design**, after the run too:
removing a lock file after releasing its lock races with a second writer that has just
opened it, so it is never removed. Its existence alone does not mean a writer is running;
the lock does. Do not delete these files to get past a refusal, and leave them out of
what you copy or show: a front end hides them.

## Step history

Every attempt the stepper made is recorded: its position, its length, its scaled error
norm, whether it was accepted, and how long it took. It is recorded whether the run was
adaptive or replayed a fixed schedule, because the embedded estimate costs nothing extra
and a replayed run still needs it: a largest scaled norm above one means a step was too
coarse for the tolerance the norm is scaled by ([stepper.md](../../dev/stepper.md) §8).
A rejected attempt that diverged, whose propagator or error overflowed (a long step
under a strong collar), records an infinite norm; the
stepper retried it at a much shorter step, so take the largest norm over the accepted
attempts. {py:func}`~solprop.output.hdf5.read_resume_state` returns the history recorded so far with the last
plane, and an appending handler numbers the next attempt where the file left off, so a
resumed run's file keeps one continuous record.

## Statistics between planes

A run whose {py:class}`~solprop.stats.StatsSpec` names a `periodic` subset also records
those statistics every `period` accepted steps, and they are stored in the same ragged
shape as the step history: flat columns for the whole run, with `step_stats/counts`
saying how many rows belong to each plane, so a resume appends and a scan needs no
padding. `step_stats/step` is the index of the accepted step a row was taken after, into
that plane's own step history — which counts rejected attempts, so it is not
`row * period`. The group is present, and empty, for a run that recorded no subset
([statistics](statistics.md#between-the-planes)).

## The TDSE response archive

A run with a TDSE response can write a second, append-only HDF5 file beside its output,
the raw response archive (`run(..., tdse_archive=TDSEArchive("run.tdse.h5"))`), holding
every provider evaluation with its exact input and raw record. The optical file stays
complete without it and records only its schema, run identifier and relative path; read
it with `open_tdse_archive` ([the TDSE response](../media/tdse.md#the-raw-response-archive)).
For a [continued source](../media/tdse.md#continuing-the-freed-electron-current) each
record also holds the provider's escaped norm and its radius, and each evaluation the
per-node record of the term.

## The schema version

Every file records its `schema_version`; this release writes and reads output
schema **4** (`solprop.output.SCHEMA_VERSION`). Schema 1 was the first released layout,
that of 0.1.0; schema 2, that of 0.2.0, adds `spectral_phase` to the record of a
{py:class}`~solprop.pulses.DataPulse`; schema 3, that of 0.3.0 and 0.4.0, makes two
changes. It stores a march snapshot's `state` and its engine `rows` without the leading
axis of one they kept before, and it records no basis identity in the plane-reference
record, whose `basis` entry is gone: a plane's basis is derived when it is read
([coupling simulations](../workflows/coupling.md)). Schema 4 adds a simulation kind,
`"crystal"`, whose file holds equal-flux branch amplitudes rather than modal or spatial
columns, with its run record ([a crystal run's record](#a-crystal-runs-record)); it is
the only change of the file format in its release, and the record and resume key of
every other kind are unchanged but for the schema number. A file of any other schema is
refused by name wherever it is opened, read or resumed, and the refusal names the file:
a file of an earlier or a later release is not read. Read such a file with the solprop
version that wrote it: a 0.1.0 file (schema 1) with solprop 0.1.x, a 0.2.0 file
(schema 2) with solprop 0.2.x, a 0.3.0 or 0.4.0 file (schema 3) with solprop 0.4.x. A
scan file is refused the
same way, by the output schema each point's run record declares, whether it is read or
resumed; its own `scan_schema_version` versions the scan container, not the records in
it, and is still 1. A resume needs the file's schema to be this one, and checks that
before it compares the records
([what a resume compares](resuming.md#what-a-resume-compares)).

Every run records its plane-reference record (`RunMetadata.reference`,
[provenance](provenance.md#the-metadata-schema)), from which a saved plane is read back
as a coherent field plane ([coupling simulations](../workflows/coupling.md)).

How a run resumes from its last plane depends on what that plane is:

- **A run that saved its steps** (`step_planes`) resumes from its last plane,
  a step's end, like any landed plane; the requested planes still to come are those
  beyond it.
- **A dense run resumes from an interpolated plane only on request.** Its planes, but
  the end and the hard kinks, are interpolated inside steps, not states the march
  passed through. A plane is interpolated when no accepted step of the run ends on it.
  When the file's last plane is one, `resume=True` is refused, with either stepper and
  whatever `interpolate_planes` the resuming run asks for;
  `resume="interpolated"` continues afresh from it and
  appends its position to the annotation `interpolated_resumes`
  (`INTERPOLATED_RESUMES_ANNOTATION`), outside the configuration hash. The position is
  written before the continuation's first step, so a session that stops or fails later
  still records where it restarted.

**Every field is recorded.** A record holds every field of every dataclass it
serialises, at its default too, so a change that adds a field to a recorded dataclass
moves the configuration hash, and a file written before it can be read but not resumed
([what a resume compares](resuming.md#what-a-resume-compares)).
An array input of more than 2²⁰ elements is recorded by the SHA-256 of its bytes, with
its dtype and shape (`ArrayDigest`), rather than inline; one whose caller states its
identity by that string instead (`StatedInput`,
[`input_identity`](../setup/running.md#many-inputs-one-backend-the-runner)).

**Large arrays sit beside the text.** Any other numeric array of more than 4096 elements
(`RECORD_ARRAY_LIMIT`), such as a per-node weight, a flux plan's coefficients or a noise
realisation, appears in `/meta/json` as a reference,
`{"__record_array__": <name>, "dtype": ..., "shape": ...}`, with its bytes in
`/meta/arrays/<name>`. The name is the SHA-256 digest of the bytes followed by the dtype
and shape, so arrays of equal bytes and different layouts are stored apart. This keeps the
text under 1 MB at 512², and the hash takes the name, so a changed element, dtype or shape
still changes the hash. Reading a file through
{py:func}`~solprop.output.hdf5.open_file` puts each array back in the record, checking its
name. A scan keeps its points' arrays in `/record_arrays/<name>`, shared between points; a point's `metadata` stays JSON and holds the references.

**When the schema is bumped.** Only for a change an older reader would misread, or
could not append to: a dataset renamed, re-laid or given new units; an attribute that
changes meaning; anything added inside `stats`, `step_history` or `step_stats`; or
anything grown per plane. A new field of the JSON run record, a new root attribute or a
new top-level group written once does not bump it: readers already tolerate them, and a
resume decides by the configuration hash (ADR-066).

**How often.** At most once between two releases. The first such change after a
release bumps the schema; every later one before the next release folds into that
version, which the next release is the first to write. Development builds between two
releases are therefore not compatible with one another: a file written by an earlier
build of the same schema may be refused, and is read with the build that wrote it.

## A worked example

```{code-block} python
import numpy as np
from solprop.grid import EnvelopeGrid
from solprop.output import HDF5Output, MemoryOutput, read_resume_state
from solprop.output.metadata import RunMetadata
from solprop.output.records import GridRecord, SavedPlane, StepperRecord
from solprop.stepper import DOPRI5, PIController

grid = EnvelopeGrid.from_limits(1.0, 835e-9, (400e-9, 2e-6), 2e-12)
metadata = RunMetadata(
    grid=GridRecord.from_grid(grid),
    modes=(),
    simulation_kind="mode_averaged",
    configuration={"gamma": 0.11},
    stepper=StepperRecord.from_settings(DOPRI5, PIController(rtol=1e-8, atol=0.0)),
)

memory = MemoryOutput()
memory.open(metadata)
memory.save(SavedPlane(z=0.0, field=np.ones((1, 1, grid.n_omega), complex)))
memory.to_file("run.h5", compression="lzf")

state = read_resume_state("run.h5")
assert state.plane.z == 0.0
assert np.array_equal(state.plane.field, memory.planes()[0].field)
```

## Periodic snapshots while computing

{py:class}`~solprop.output.snapshots.SnapshotController` makes an immutable local
snapshot without rebuilding the backend, TDSE binding, native model or response
plans. Pass it as `snapshots=` to `Simulation.run` or a propagation convenience
function. The default, `None`, leaves the run unchanged. This is an execution policy,
outside the scientific configuration hash; `SimulationRunner`'s restriction on
reusing TDSE across inputs still applies.

A snapshot requires an HDF5 run with `fields="all"`, and it is taken with interpolated
planes too
([SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md)). With `interpolate_planes=True` a
request is taken at the end of the step that crossed the plane being saved, once every
plane that step crossed has been saved, so the snapshot holds a state the march passed
through and `resume=True` continues it without `resume="interpolated"`. Adams runs must allow retained
history: explicit `resume_history=False` is refused, and a requested snapshot keeps
history even above the automatic retention-size cutoff. Every backend's Adams history
is supported, the native backend's resident one included: its engine copies the
history's rows to the host for the snapshot. Snapshots are qualified by fault
injection and fresh-process resumes on NumPy, on native CPU Adams and
Runge–Kutta runs and on short native TDSE windows; resuming a haCC snapshot in a fresh
process has not been qualified.

A request is serviced at the next accepted endpoint, after its archive trial
decision, optical observation, march state and cumulative execution record have
committed. Where no plane is saved there, the endpoint's field is written as a
*running checkpoint*: the existing terminal-checkpoint record, beside a `running`
outcome at the same position, holding the attempts and periodic rows since the last
plane without taking them from it; the next saved plane still receives them and
supersedes the checkpoint. A snapshot adds no save landing and no atomic evaluation,
and it does not change adaptive stepping. A request at the final endpoint still
records `running`; completion is recorded only when the live run finishes.

This short example requests one snapshot explicitly and restores it. In a fresh
process, reconstruct the same `Simulation` before the last call.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from solprop.driver import Simulation
from solprop.output import SnapshotController, read_snapshot, restore_snapshot

simulation = Simulation.from_gnlse(
    0.11,
    0.001,
    [0.0, 0.0, -1.183e-26],
    wavelength=835e-9,
    wavelength_limits=(500e-9, 2e-6),
    trange=1.4e-12,
    width=100e-15,
    peak_power=9.8,
    shape="sech",
    dz_init=1e-4,
    dz_max=1e-4,
)
with TemporaryDirectory() as temporary:
    directory = Path(temporary)
    snapshots = SnapshotController(directory / "snapshots", interval_seconds=1800)
    snapshots.request()
    simulation.run(directory / "working.h5", snapshots=snapshots, progress="none")
    attempt = snapshots.last_result
    assert attempt is not None and attempt.disposition == "published"
    info = read_snapshot(attempt.generation)
    files = restore_snapshot(info.directory, directory / "restored")
    simulation.run(
        files.output, resume=True, tdse_archive=files.tdse_archive, progress="none"
    )
```

`interval_seconds` is positive and finite, measured with a monotonic clock from the
start of propagation, after preparation. It restarts after successful publication.
`request()` only sets a coalescing request flag. An application's signal handler may
call it; solprop installs no signal handler to request snapshots automatically:

```text
previous = signal.signal(signal.SIGUSR1, lambda number, frame: snapshots.request())
try:
    simulation.run("working.h5", snapshots=snapshots)
finally:
    signal.signal(signal.SIGUSR1, previous)
```

The frozen `last_result` describes the latest attempt: `published`, `deferred` or
`failed`, generation path if published, accepted position in metres, bytes copied,
copy/verification time and total pause time in seconds, and any failure. Failures and
capacity deferrals are logged, without Python warnings.

### Files, ownership and publication

At the boundary, solprop flushes and closes just the two HDF5 handles, retaining
both writer objects and their persistent advisory locks. It copies the closed
optical file and, when referenced, the TDSE archive with bounded buffers. Their
relative paths are preserved. Destination checksums and checkpoint identities are
verified before a versioned `manifest.json` is written last and the staging directory
is atomically renamed. Published files are read-only. The writers then reopen and
validate the working files in the same archive session before computation continues.
No native resource is closed during this pause.

The manifest records configuration/provider identities, native execution provenance,
archive UUID and session, position, next save index, saved-plane count, cumulative
logical/native accounting, relative filenames, sizes and SHA-256 checksums. The
manifest schema is independent of the existing optical and archive schemas. Its
`versions` and `git` fields describe the current execution, including after a resume;
the optical file keeps its original creation metadata. A directory
without a published manifest, including a hidden `.snapshot-*` directory, is
incomplete. Never resume in a published directory: use
{py:func}`~solprop.output.snapshots.restore_snapshot` to create writable working files.

The writers keep their [writer-lock sidecars](#the-writer-lock-sidecar) held across the
pause, while the HDF5 handles are closed. Use a filesystem that supports advisory locking
and atomic directory rename.

### Bounded external transport

`max_snapshots=3` bounds all completed and incomplete generations, including staging;
the minimum is one. Only one copy runs at once. At capacity, computation continues
with one pending request. Solprop never deletes completed generations. Copy failures
and capacity deferrals retry at an eligible boundary after 60 seconds; a new explicit
request permits an earlier attempt. An unremovable failed staging directory still
counts against capacity.

Transport belongs in a separate campaign controller. For example, the following
pseudocode uses one upload at a time, verifies remote checksums before retiring local
copies, and retains the preceding verified generation. It must not upload the live
working files or change a generation that an upload is reading.

```text
for generation in published_manifests_ordered_by_checkpoint(store):
    info = read_snapshot(generation)       # ignore hidden staging directories
    upload_and_verify(info.directory)     # synchronous: at most one upload
    record_verified_remote_copy(info)
    retire_older_local_generations(keep_latest_verified=2)
```

This controller runs after publication while propagation continues. Retirement frees
capacity for the pending request; it should coordinate with its own upload workers
and keep a verified predecessor. No transport client, cloud credentials or AWS
library is part of solprop.

### Interruptions and failures

TERM and Ctrl-C wait through checkpoint persistence, suspension, copying, publication
and reopening. Pending termination is delivered after safe reopening, before another
step or atomic call. Application handlers are restored and their deferred calls
retain the application's behaviour. Signal latency includes both the current native
operation and the snapshot transaction; there is no hard shutdown deadline.
As with ordinary run signal handling, this deferral applies when propagation runs
in Python's main thread.

A copy, checksum or publication failure preserves prior generations. The run may
continue only after both working writers reopen and validate. For example, a full
snapshot disk produces a logged `failed` result and a delayed retry; a controller
can free capacity and call `request()` to retry sooner. Checkpoint writing, handle
closure or reopening failures stop the run clearly. The primary failure is retained
and cleanup failures are attached. A generation already published remains usable
even if the working files fail to reopen. A hard kill can leave a hidden incomplete
generation, but earlier complete generations remain independently verifiable.

A failed handle close retains writer ownership. Calling the writer's `close()`
again retries cleanup, including after a failed post-run annotation. If archive
creation fails before it can return a writer and its handle also cannot close,
ownership remains held until process exit; the exception reports both failures.

The recipe stored in a run's output and the result capabilities were proposed and
carried out by [SEP 41](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0041-recipes-and-front-ends.md).
