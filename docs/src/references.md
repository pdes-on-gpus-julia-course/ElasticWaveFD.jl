# References

## How to cite ElasticWaveFD.jl

If you use ElasticWaveFD.jl in your work, please cite it. The repository contains a
[`CITATION.cff`](https://github.com/pdes-on-gpus-julia-course/ElasticWaveFD.jl/blob/main/CITATION.cff)
file, from which GitHub generates APA and BibTeX entries ("Cite this repository" on the
repository page). In BibTeX:

```bibtex
@software{ElasticWaveFD,
  author  = {Obrist, Philipp and Stalder, Daniel},
  title   = {{ElasticWaveFD.jl}: 2D and 3D elastic wave propagation with finite differences on CPUs and GPUs},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/pdes-on-gpus-julia-course/ElasticWaveFD.jl},
  note    = {Final project of the course Solving partial differential equations in parallel
             on GPUs (101-0250-01L), ETH Zurich}
}
```

or as text:

> Obrist, P., & Stalder, D. (2026). *ElasticWaveFD.jl: 2D and 3D elastic wave propagation with finite
> differences on CPUs and GPUs* (Version 1.0.0) [Computer software].
> <https://github.com/pdes-on-gpus-julia-course/ElasticWaveFD.jl>

Please cite the version you used.

## Literature

- **Virieux, J. (1986).** P-SV wave propagation in heterogeneous media: Velocity-stress
  finite-difference method. *Geophysics*, 51(4), 889–901.
  [doi:10.1190/1.1442147](https://doi.org/10.1190/1.1442147)

  The staggered-grid finite-difference scheme for P-SV waves that ElasticWaveFD.jl implements:
  the velocities on the cell faces, the normal stresses in the cell centres and the shear stress
  on the vertices, advanced with second order in space and time.

- **Moczo, P., Kristek, J., & Gális, M. (2014).** *The Finite-Difference Modelling of Earthquake
  Motions: Waves and Ruptures.* Cambridge University Press.
  [doi:10.1017/CBO9781139236911](https://doi.org/10.1017/CBO9781139236911)

  A comprehensive introduction to finite differences in seismology: staggered grids, the
  averaging of material properties at interfaces, stability, numerical dispersion and boundary
  conditions.

## Course

ElasticWaveFD.jl is the final project *Seismology: elastic wave propagation* of the course

- **Solving partial differential equations in parallel on GPUs** (101-0250-01L), ETH Zurich,
  Fall 2026. <https://pde-on-gpu.vaw.ethz.ch>

The project description defines the model, the reference setup (a point pulse with a closed-form
solution) and the verification checks that the [Manual](@ref) describes. The course also
introduced the tools the package is built on: [ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl)
for the kernels on CPUs and GPUs, [ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl)
for several GPUs, and the effective memory throughput ``T_\text{eff}`` as the performance metric
(see [Performance and scaling](@ref)).
