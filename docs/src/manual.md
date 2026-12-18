```@meta
CurrentModule = ElasticWaveFD
```

# Manual

ElasticWaveFD.jl supports:

- simulating elastic waves in 2D and 3D on a staggered grid, with the material properties stored as arrays
  (so heterogeneous media only need a different initialisation),
- running the same simulation on CPUs and GPUs,
- verifying the solver against an exact solution and conservation laws,
- measuring its performance.

## Model

The medium is linear elastic and isotropic, with density ``\rho``, bulk modulus ``K`` and shear
modulus ``G``. For the displacement ``\boldsymbol U = (U_x, U_y)`` and the velocity
``\boldsymbol V = \partial \boldsymbol U / \partial t``, the package solves the conservation of
momentum

```math
\rho \frac{\partial \boldsymbol V}{\partial t} = \nabla \cdot \boldsymbol\sigma,
\qquad \frac{\partial \boldsymbol U}{\partial t} = \boldsymbol V,
```

with Hooke's law

```math
\begin{aligned}
\sigma_{xx} &= K \nabla\cdot\boldsymbol U + 2G\left(\frac{\partial U_x}{\partial x} - \frac13 \nabla\cdot\boldsymbol U\right), \\
\sigma_{yy} &= K \nabla\cdot\boldsymbol U + 2G\left(\frac{\partial U_y}{\partial y} - \frac13 \nabla\cdot\boldsymbol U\right), \\
\tau_{xy} &= G\left(\frac{\partial U_x}{\partial y} + \frac{\partial U_y}{\partial x}\right).
\end{aligned}
```

In 3D, ``\boldsymbol U = (U_x, U_y, U_z)``, with ``\sigma_{zz}``, ``\tau_{xz}`` and ``\tau_{yz}``
analogous. The P- and S-wave velocities are ``v_p = \sqrt{(K + 4G/3)/\rho}`` and ``v_s = \sqrt{G/\rho}``.
By default, all boundaries are free slip: zero normal displacement and zero shear stress; a free
surface and absorbing layers are optional (see [Boundary conditions](@ref)).

## Numerics

The equations are discretised with finite differences on a staggered grid, the scheme that
Virieux (1986) introduced for P-SV waves; Moczo et al. (2014) give a comprehensive introduction to
finite differences in seismology (see [References](@ref)).

### Staggered grid

| Quantity | Location | Array size |
|---|---|---|
| ``U_x``, ``V_x`` | x-faces | ``(n_x+1) \times n_y`` |
| ``U_y``, ``V_y`` | y-faces | ``n_x \times (n_y+1)`` |
| ``\sigma_{xx}``, ``\sigma_{yy}``, ``K``, ``G`` | cell centres | ``n_x \times n_y`` |
| ``\tau_{xy}`` | vertices | ``(n_x+1) \times (n_y+1)`` |

In 3D, ``U_z``, ``V_z`` are on the z-faces, ``\sigma_{zz}`` in the cell centres, and the shear
stresses on the edges: ``\tau_{xy}`` on the edges along z (``(n_x+1) \times (n_y+1) \times n_z``),
``\tau_{xz}`` along y and ``\tau_{yz}`` along x.

The density is averaged arithmetically onto the faces, the shear modulus harmonically onto the
vertices (edges in 3D, [`Material`](@ref)). Every difference is centred, so the scheme is second order in space.

### Time stepping

Time is integrated with the leapfrog scheme: the velocities live at the half steps, between the
displacements and stresses at the full steps, so the scheme is second order in time as well. Each
step is written as:

1. stresses from the displacements ``\boldsymbol U^n``,
2. velocities ``\boldsymbol V^{n+1/2} = \boldsymbol V^{n-1/2} + \Delta t\, \nabla\cdot\boldsymbol\sigma^n / \rho``,
3. displacements ``\boldsymbol U^{n+1} = \boldsymbol U^n + \Delta t\, \boldsymbol V^{n+1/2}``.

The medium starts at rest, so the first velocity update is a half step. The time step is the CFL
limit ``1 / (v_p \sqrt{1/\Delta x^2 + 1/\Delta y^2})`` (``+ 1/\Delta z^2`` in 3D), divided by 1.1.

### Boundary conditions

[`Boundaries`](@ref) chooses what happens at the walls of the domain; pass it to
[`setup_point_pulse`](@ref) as `boundaries`. All three work in 2D and 3D, on one or several
processes. The top is the upper wall of the last axis (``y`` in 2D, ``z`` in 3D).

- **Free slip** (default): nothing moves through a wall (``V_n = 0`` on the boundary faces) and
  there is no shear stress along it (``\tau_{xy} = 0`` on the boundary vertices). Waves are
  reflected completely and the energy stays in the domain.
- **Free surface** (`free_surface = true`): the top wall is traction free,
  ``\sigma_{yy} = \tau_{xy} = 0``, like the surface of the Earth. ``\tau_{xy}`` already vanishes
  on the top vertices. ``\sigma_{yy}`` lives half a cell below the wall, so it is mirrored with the
  opposite sign above the wall, which makes it zero on the wall, and the top faces move with
  ``\partial_t V_y = (-2\sigma_{yy}/\Delta y + \partial_x \tau_{xy})/\rho``. Rayleigh waves travel
  along the surface, at ``c_R \approx 0.9194\, v_s`` in a Poisson solid. In 3D the same holds for
  ``\sigma_{zz}`` and ``V_z`` on the top wall ``z = l_z/2``, where ``\tau_{xz}`` and ``\tau_{yz}``
  vanish.
- **Absorbing layers** (`absorbing = n`): in ``n`` cells along the walls (except a free surface),
  the velocity equation gets a damping term,
  ``\rho\, \partial_t \boldsymbol V = \nabla\cdot\boldsymbol\sigma - \rho\,\eta\,\boldsymbol V``,
  with ``\eta = \eta_{0x}\, p_x^2 + \eta_{0y}\, p_y^2``, where ``p_x = d_x/n`` and
  ``p_y = d_y/n`` are the depths into the layers along the left/right and bottom/top walls
  (0 at their inner edge, 1 at the wall). The damping grows gently, so that the waves enter with
  little reflection and are damped out inside. A layer of ``n`` cells is ``n\Delta x`` thick along
  x and ``n\Delta y`` along y, so each direction gets its own
  ``\eta_{0x} = 3 v_p \ln(1/R) / (n\Delta x)`` and ``\eta_{0y} = 3 v_p \ln(1/R) / (n\Delta y)``,
  such that a wave has the amplitude `R` (default 3 %) left after crossing any layer to the wall
  and back, also for ``\Delta x \neq \Delta y`` ([`boundary_parameters`](@ref)). The damping is
  implicit, ``\boldsymbol V^{n+1/2} = (\boldsymbol V^{n-1/2} + \Delta t\, \nabla\cdot\boldsymbol\sigma/\rho)/(1 + \eta\Delta t)``,
  so it is stable for any ``\eta``.

The layers and the free surface are computed in the velocity kernel from the global position of
each face, so they cost no memory traffic and work on several processes too.

## Running a simulation

[`setup_point_pulse`](@ref) returns three things:

- `s`, a [`State`](@ref): the fields that change in time (displacements, velocities, stresses),
- `m`, a [`Material`](@ref): the material properties on the staggered grid,
- `p`, a named tuple of everything that stays on the CPU: the [`Receiver`](@ref) `p.receiver`
  with the seismograms `p.receiver.U[k]`, the exact ones `p.Ue[k]` at the times `p.tr`, the
  initial condition `p.pulse` (a [`PointPulse`](@ref)), the boundary conditions `p.boundary`
  ([`BoundaryParameters`](@ref)), the [`Grid`](@ref) `p.grid` and the scalars (`p.Δt`, `p.nt`).

`s` and `m` live on the chosen backend. [`run_point_pulse`](@ref) runs the simulation to the end
time and returns their relative L2 errors `L2_err[k]`; a single time step is [`step!`](@ref).

```julia
s, m, p = setup_point_pulse(ThreadsCPU(), 256; ttot = 7.0)
err = run_point_pulse(s, m, p; nout = 10, callback = (it, t) -> nothing)
```

[`setup_point_pulse`](@ref) is the homogeneous reference case. For other media, initial
conditions or receivers, build the pieces yourself: a [`Grid`](@ref), the fields
[`State`](@ref), the [`Material`](@ref), the [`Boundaries`](@ref), and run [`simulate`](@ref).

The material can be any heterogeneous medium, defined as a function `medium(x...) -> (; ρ, K, G)`
that takes the coordinates of a point (`x, y` in 2D, `x, y, z` in 3D) and returns its density,
bulk and shear modulus as a named tuple; [`Material`](@ref)`(g, medium)` builds the material from
it. The function is evaluated on the CPU at the cell centres, and the results are converted to the
array type of the backend, so the same medium works on every backend and on several processes.
A [`Homogeneous`](@ref) medium is such a function. For example, two layers with a slower one below
``y = 0``:

```julia
using ElasticWaveFD
g = Grid(ThreadsCPU(), (256, 256))
s = State(g)
set_initial!(s, g, initial_displacement(PointPulse()))
# (; ρ, K, G) at the point (x, y): vp = 0.8 below y = 0, else 1; ρ = 1 and vs = vp/√3
function two_layers(x, y)
    vp = y < 0 ? 0.8 : 1.0
    return Homogeneous(; vp)(x, y)
end
m = Material(g, two_layers)
Δt, nt = stable_time_step_size(g, 1.0, 7.0) 
receivers = [Receiver(g, (1.5, 0.0), nt)]
b = ElasticWaveFD.boundary_parameters(Boundaries(; absorbing = 20), g, 1.0)
simulate(s, m, g, receivers, Δt, nt; nout = nt, callback = (it, t) -> nothing, boundary = b)
```

More complex examples are shown in [Examples](@ref).

Alternatively, [`Material`](@ref)`(ρ, K, G)` takes the three properties as arrays in the cell
centres; they must already be arrays of the backend, e.g. converted with `adapt(g.backend, ρ)`.

## Backends

| Backend | Requirement |
|---|---|
| [`ThreadsCPU`](@ref)`()` | none; start Julia with `-t auto` to use all cores |
| [`CUDAGPU`](@ref)`()` | `using CUDA`, which loads the CUDA extension; an NVIDIA GPU |
| [`ROCmGPU`](@ref)`()` | `using AMDGPU`, which loads the AMDGPU extension; an AMD GPU |

Each backend compiles the same kernels with ParallelStencil. On a GPU, the fields stay on the
device; only the receiver values are copied back to the CPU in each step. Copy fields for plotting
with `Array(s.U[1])`.

To run on several processes (several GPUs or CPU nodes), wrap a backend in
[`Distributed`](@ref)`(backend)`, after `init_global_grid` of ImplicitGlobalGrid.jl: the domain is
split into one local grid per process, which exchange the velocities on their boundaries (halos)
in every step, by default hidden behind the interior update. The same code then runs on one or
many processes; see [Running on Daint (CSCS)](@ref) and [Performance and scaling](@ref).

## Verification

### Convergence

The point pulse has a closed-form solution ([`U_exact`](@ref)) for an unbounded medium, valid at
the receiver until the first boundary reflection arrives ([`first_reflection_time`](@ref)). The
relative L2 error of the seismograms decreases by a factor of about 4 when the grid spacing is
halved, i.e. the solver is second order (`scripts/convergence.jl`). The same holds for sources
from different directions and for different source and receiver positions
(`scripts/convergence_sources.jl`). Mirroring a source across a symmetry line through the receiver
gives the same errors up to round-off, which checks that the solver treats both directions
identically. In 3D, the errors also decrease by a factor of about 4, with different cell sizes
along the axes (`test/integration.jl`).

### Pure P and pure S sources

With only a P source (`Aψ = 0`), ``\nabla\times\boldsymbol U`` stays zero up to the discretisation
error and ``U_y`` vanishes at the receiver; with only an S source (`Aφ = 0`),
``\nabla\cdot\boldsymbol U`` stays zero and ``U_x`` vanishes at the receiver
(`scripts/pure_sources.jl`, see [`divergence`](@ref), [`curl`](@ref)).

### Energy

The total energy ``E = \int \tfrac12 \rho |\boldsymbol V|^2 + \tfrac12 \boldsymbol\sigma :
\boldsymbol\varepsilon \, dA`` ([`energy`](@ref)) oscillates slightly, because the velocities live
half a step apart from the displacements, but does not drift, also after many reflections from the
boundaries (`scripts/energy.jl`).

### Boundaries

With a free surface the energy is conserved as with free-slip walls. Absorbing layers of 16 cells
take more than 99 % of it out of the domain within ``t = 30``, and a free surface carries a
Rayleigh wave whose speed agrees with ``c_R = v_s\sqrt{2 - 2/\sqrt3}`` within 2 %
(`test/integration.jl`, `scripts/boundaries.jl`).

## Performance

`scripts/performance.jl` measures the effective memory throughput of one time step,

```math
T_\text{eff} = \frac{A_\text{eff}}{t_\text{it}}, \qquad
A_\text{eff} = (2 \cdot 4 + 5)\, n_x n_y \cdot 8\ \text{bytes}\ \text{(2D)}, \qquad
A_\text{eff} = (2 \cdot 6 + 8)\, n_x n_y n_z \cdot 8\ \text{bytes}\ \text{(3D)},
```

(the displacements and velocities read and written, the material arrays only read) and compares
it with the throughput of a plain memory copy on the same backend; `scripts/weak_scaling.jl`
measures the weak scaling on several GPUs. It measures 2D or 3D (with the argument `3`). The results on Daint are on
the page [Performance and scaling](@ref).

## Scripts

The scripts select the backend with the environment variable `BACKEND`:

```bash
julia -t auto --project=scripts scripts/convergence.jl          # CPU, all cores
BACKEND=CUDA julia --project=scripts scripts/convergence.jl     # NVIDIA GPU
BACKEND=CUDA julia --project=scripts scripts/run_all.jl         # all scripts, reports failures
```

## Tests

The tests select the backend with the same environment variable `BACKEND`:

```bash
julia --project -e 'using Pkg; Pkg.test()'                                   # all, on the CPU
julia --project -e 'using Pkg; Pkg.test(test_args = ["reference"])'          # one file
BACKEND=CUDA julia --project -e 'using Pkg; Pkg.test()'                      # on the GPU
julia --project -e 'using Pkg; Pkg.test(test_args = ["distributed"])'        # multi-process
```

`test/distributed.jl` runs the [`Distributed`](@ref) backend on 2 × 1 and 2 × 2 processes
and compares it with the serial run. `Pkg.test` starts one MPI job per process grid, with
MPI.jl's `mpiexec`; on GPUs, each process needs its own GPU.
