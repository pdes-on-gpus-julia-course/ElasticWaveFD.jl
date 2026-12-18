# Examples

The demos in `examples/` show the solver on setups in 2D and 3D. Each one is a single script
that builds a medium, runs it and saves an animation. They have their own environment, with
CairoMakie for the figures. To run the examples use

```bash
julia --project=examples -e 'using Pkg; Pkg.instantiate()'      # once
julia -t auto --project=examples examples/two_layers.jl         # CPU, all cores
BACKEND=CUDA julia --project=examples examples/layer_3d.jl      # or for NVIDIA GPU
```

For a GPU, add its package to the environment first (`Pkg.add("CUDA")` or `Pkg.add("AMDGPU")`);
[Backends](@ref) lists what each backend needs. The demos run on one process, CPU or GPU. To
spread one over several GPUs, wrap its backend in [`Distributed`](@ref) as described there; the
figures then need the fields gathered from all processes, since each holds only its part of the
grid.

The animations and figures go to `results/`. Each demo is a function whose keyword arguments
(grid size `n`, domain size `l`, media, source and receiver positions) are listed in its
docstring; the last line of the script calls it with the defaults.

| Demo | Shows | Prints |
|:-----|:------|:-------|
| `two_layers.jl` | reflected, transmitted and converted waves at a slanted interface | energy left in the domain |
| `ocean_bottom.jl` | sound, head and Scholte waves at a soft seabed | Scholte speed, record section with arrival times |
| `time_reversal.jl` | a scattered pulse refocusing after the velocities are reversed | difference to the initial pulse |
| `lens.jl` | a P front focused by a slow inclusion, with P-to-S conversion | — |
| `box_3d.jl` | a 3D pulse reflected by free-slip walls | errors against the exact solution |
| `layer_3d.jl` | surface waves from a buried explosion below a soft layer | energy left in the domain, peak ground velocity map |

## Two layers

![Ux and Uy after the pulse has crossed the slanted interface](assets/examples/two_layers.png)

A point pulse above a slanted interface between a slow upper and a fast lower layer. The
animation shows `Ux` and `Uy` with the reflected, transmitted and converted P and S waves, and
the seismograms at one receiver. Absorbing layers along all walls let the waves leave; the
script prints the fraction of the energy ([`energy`](@ref)) left in the domain at the end. The
medium is a function of the position, as [`Material`](@ref) takes it, built from two
[`Homogeneous`](@ref) media.

## Ocean bottom

![sound, head and Scholte waves at the seabed](assets/examples/ocean_bottom.png)

A P source in water just above a seabed whose shear velocity is below the sound speed of
water. Besides the sound wave and the head wave refracted along the seabed, a Scholte wave
travels along the interface, slower than any body wave. Receivers on the seabed record the
section `Uy(offset, t)`, which is drawn with the arrival times of the three waves; the Scholte
speed is the root of the fluid-loaded Rayleigh function. The top wall is a free surface (the
sea surface, see [`Boundaries`](@ref)), and the run ends before its reflection reaches the
seabed.

## Time reversal

![the pulse scattered by the inclusions](assets/examples/time_reversal.png)

A P pulse scatters in a random medium into a coda of P and S waves. After the velocities are
reversed, every wave runs back the way it came and the coda refocuses into the initial pulse.
The staggered leapfrog scheme is exactly reversible, so the printed difference to the initial
displacement is at round-off. The script drives [`step!`](@ref) itself instead of
[`simulate`](@ref).

## Acoustic lens

![the P front focused by the slow inclusion](assets/examples/lens.png)

A P wave from a distant source crosses a slow circular inclusion. The part of the front that
passes through the inclusion is delayed most at its centre, so the front bends inwards and
focuses behind it, while the boundary of the inclusion converts part of the P wave into S
waves. The panels show the P part `∇⋅U` and the S part `∇×U` of the displacement
([`divergence`](@ref), [`curl`](@ref)) over the medium.

## Explosion in a box

![the pulse in the free-slip box with the seismograms](assets/examples/box_3d.png)

A P pulse in a homogeneous box with free-slip walls. A free-slip wall reflects like a mirror:
the reflected wave is the one a copy of the source behind the wall would send. Summing the
free-space pulse ([`U_exact`](@ref)) over all these copies gives the exact solution, against
which the seismograms on a line through the source are compared through several reflections.
The animation shows `∇⋅U` on the three planes through the source, drawn on the back walls, and
three of the seismograms over the exact ones.

## Layer over a half-space

![the cut-away block with Uz and the seismograms](assets/examples/layer_3d.png)

An explosion buried in a stiff half-space below a soft surface layer, the geometry of the
LOH.1 benchmark (scaled, and with an explosion for its double-couple source). The waves
refract into the slow layer, reverberate between the free surface and the interface and turn
into surface waves. The animation shows `Uz` on a block cut open along the vertical plane
through the source: the surface map on top, the section on the cut face, with seismograms at
three surface receivers; a second figure maps the peak ground velocity on the surface. The
top wall is a free surface, absorbing layers line the others.
