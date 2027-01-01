# Free-space propagation

Free-space calculations describe a beam in a bulk medium. Choose a radial grid
when cylindrical symmetry is appropriate, a Cartesian grid for two transverse
coordinates, or a line grid for a field uniform in one direction. Read the
[spatial overview](../../introduction/spatial-description.md) first if this choice
is unfamiliar. The [radial filament lesson](../../introduction/lessons/plot_03_filament.rst)
and [Cartesian crossing beams](../../introduction/lessons/plot_04_crossing_beams.rst)
introduce the main workflows. The [focused examples](../../auto_tutorials/free_space/index.rst)
extend them to focusing, diffraction and analysis. The
[capillary coupling tutorial](../../auto_tutorials/free_space/plot_08_radial_capillary_coupling.rst)
prepares a beam in a gas gap and couples its entrance field into a capillary.
[χ⁽²⁾ crystals](crystals.md) propagates light through a birefringent crystal with a
second-order tensor, on a plane wave, a line or a Cartesian grid.
[Faces and plates](faces-and-plates.md) takes light through crystal faces, waveplates and tilted
windows, and follows a pump from the air through two crystals.
Three gallery pages use them: a
[wedge interferometer](../../auto_tutorials/free_space/plot_16_wedge_interferometer.rst), a
[crossed-beam FROG measurement](../../auto_examples/crystals/plot_01_crossed_beam_frog.rst) and a
[frequency tripler](../../auto_examples/crystals/plot_02_frequency_tripler.rst).

```{toctree}
:maxdepth: 1

beams
model
guides
flux
hankel
cartesian
crystals
faces-and-plates
```
