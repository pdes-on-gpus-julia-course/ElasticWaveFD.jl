# Running on Daint (CSCS)

Daint's GH200 nodes have NVIDIA GPUs, so the package runs there with the `CUDAGPU()` backend.
Julia is provided through the `julia` uenv (see the
[CSCS documentation](https://docs.cscs.ch/software/prgenv/julia/)).

## Setup, once, on the login node

Precompile everything on the login node, so that it does not take time from the GPU job:

```bash
uenv start julia/26.3:v1 --view=juliaup
cd ElasticWaveFD.jl
julia --project=scripts -e 'using Pkg; Pkg.add("CUDA"); Pkg.instantiate(); Pkg.precompile()'
julia --project=scripts -e 'using CUDA, CairoMakie, ElasticWaveFD'   # also builds the CUDA extension
exit
```

Use the uenv version you pulled (`uenv image ls`). With only the `juliaup` view, CUDA.jl uses its
own CUDA libraries; adding the `modules` view can cause warnings about libraries loaded from a
system path.

## Running on a GPU node

```bash
srun --account=<your_account> --partition=debug --time=00:30:00 --pty bash
uenv start julia/26.3:v1 --view=juliaup
cd ElasticWaveFD.jl
nvidia-smi                                                       # the GPUs should be listed
BACKEND=CUDA julia --project=scripts scripts/convergence.jl
julia --project -e 'using Pkg; Pkg.test(test_args = ["--backend=CUDA"])'
```

Results (figures, videos) are written to `results/`. Copy them to your computer from there:

```bash
scp daint:ElasticWaveFD.jl/results/elastic_wave_propagation_2d.mp4 .
```

## Troubleshooting

- **No output for minutes:** the first run in a new environment precompiles CUDA and CairoMakie
  and compiles the GPU kernels. Precompile on the login node first (see above).
- **"attempting to remove probably stale pidfile":** a precompilation was interrupted; harmless.
- **"failed to find source of parent package":** the environment's `Manifest.toml` is
  inconsistent, e.g. after mixing Julia versions. Run `Pkg.resolve()`, or delete
  `scripts/Manifest.toml` and run `Pkg.instantiate()` again.
- **Checking that it runs on the GPU:** `typeof(s.Ux)` is a `CuArray`, and `nvidia-smi` in a
  second shell on the same node (`srun --jobid=<id> --overlap --pty bash`) shows the Julia process.
