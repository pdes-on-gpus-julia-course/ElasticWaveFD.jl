# ElasticWaveFD.jl
<p align="center">
  <img src="docs/src/assets/logo.svg" alt="ElasticWaveFD.jl logo" width="180">
</p>

[![CI](https://github.com/pdes-on-gpus-julia-course/ElasticWaveFD.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/pdes-on-gpus-julia-course/ElasticWaveFD.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Docs: stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://pdes-on-gpus-julia-course.github.io/ElasticWaveFD.jl/stable/)
[![Docs: dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://pdes-on-gpus-julia-course.github.io/ElasticWaveFD.jl/dev/)
[![Code Style: SciML](https://img.shields.io/static/v1?label=code%20style&message=SciML&color=9558b2&labelColor=389826)](https://github.com/SciML/SciMLStyle)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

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

- The [Manual](https://pdes-on-gpus-julia-course.github.io/ElasticWaveFD.jl/stable/manual/) explains
  the model, the numerics, the backends and the verification.
- The [Examples](https://pdes-on-gpus-julia-course.github.io/ElasticWaveFD.jl/stable/examples/)
  walk through the demos in [`examples/`](examples).
- [Running on Daint (CSCS)](https://pdes-on-gpus-julia-course.github.io/ElasticWaveFD.jl/stable/daint/)
  shows how to run on the GH200 nodes of Daint.
- [Performance and scaling](https://pdes-on-gpus-julia-course.github.io/ElasticWaveFD.jl/stable/performance/)
  shows the memory throughput on one GPU and the weak scaling on up to 16 GPUs.
- The [API reference](https://pdes-on-gpus-julia-course.github.io/ElasticWaveFD.jl/stable/reference/)
  lists all functions and types.
- [References](https://pdes-on-gpus-julia-course.github.io/ElasticWaveFD.jl/stable/references/)
  lists the literature and the course the package is based on.
- The verification and performance scripts are in [`scripts/`](scripts).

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

## Citing

If you use ElasticWaveFD.jl in your work, please cite it. GitHub generates APA and BibTeX entries
from [`CITATION.cff`](CITATION.cff) ("Cite this repository"); the
[documentation](https://pdes-on-gpus-julia-course.github.io/ElasticWaveFD.jl/stable/references/) also
has a BibTeX entry.

# Declaration of LLM use

Large language models were used during the development of this package. In particular, Claude (Anthropic) assisted as a tutor
when writing the source code to answer questions about Julia syntax, troubleshoot syntax errors and help resolve Julia-related issues,
particularly when working on Daint. It was also used to generate parts of (plotting) scripts, parts of the CI pipeline, and the
documentation setup. The demo scripts in `examples/` and the description of their physical setups on the Examples page of
the documentation were generated with AI.
