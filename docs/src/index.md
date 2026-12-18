# ElasticWaveFD.jl

ElasticWaveFD.jl simulates **elastic wave propagation in 2D** (P-SV) **and 3D** with finite differences on a
staggered grid. The same code runs on **CPUs** (multithreaded) and on **GPUs** (NVIDIA via CUDA,
AMD via AMDGPU), written once with [ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl).
It is verified against the closed-form solution of a point pulse, and against the conservation
laws of the continuous problem.

## Installation

The package is not registered. Add it from GitHub in Julia's package mode (press `]` in the REPL):

```julia
pkg> add https://github.com/pdes-on-gpus-julia-course/ElasticWaveFD.jl
```

For the GPU backends, also add `CUDA` (NVIDIA) or `AMDGPU` (AMD).

## Documentation

- The [Manual](@ref) explains the model, the numerics, the backends and the verification.
- [Examples](@ref) shows more complex applications of this package.
- [Performance and scaling](@ref) shows the memory throughput on one GPU and the weak scaling on
  up to 16 GPUs of Daint.
- [Running on Daint (CSCS)](@ref) shows how to run on the GH200 nodes of Daint.
- [References](@ref) lists the literature and the course, and how to cite this package.
- The [API reference](@ref) lists all functions and types.

## Quick Start

Set up the reference case, a point pulse in a homogeneous medium, on a 256 × 256 grid and run it
to the end time:

```julia
using ElasticWaveFD

s, m, p = setup_point_pulse(ThreadsCPU(), 256)
err = run_point_pulse(s, m, p)
```

`err` holds the relative L2 errors of the seismograms at the receiver, compared with the exact
solution. On a GPU, load its package and pick its backend:

```julia
using CUDA, ElasticWaveFD

s, m, p = setup_point_pulse(CUDAGPU(), 1024)
err = run_point_pulse(s, m, p)
```

To do something during the run, e.g. plot the fields, pass a `callback(it, t)` that is called
every `nout` steps:

```julia
run_point_pulse(s, m, p; nout = 10, callback = (it, t) -> println("step $it, t = $t"))
```

## Citing

If you use ElasticWaveFD.jl in your work, please cite it; see [How to cite ElasticWaveFD.jl](@ref).
