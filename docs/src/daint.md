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
julia --project=test -e 'using Pkg; Pkg.add("CUDA"); Pkg.instantiate(); Pkg.precompile()'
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
BACKEND=CUDA julia --project -e 'using Pkg; Pkg.test()'
```

Results (figures, videos) are written to `results/`. Copy them to your computer from there:

```bash
scp daint:ElasticWaveFD.jl/results/elastic_wave_propagation_2d.mp4 .
```

## Running on several GPUs

Request all nodes once (4 GPUs each) and start every run inside the allocation:

```bash
salloc --account=<your_account> --nodes=4 --ntasks-per-node=4 --gpus-per-task=1 --time=00:30:00
cd ElasticWaveFD.jl
export MPICH_GPU_SUPPORT_ENABLED=1   # CUDA-aware MPI
export IGG_CUDAAWARE_MPI=1           # ImplicitGlobalGrid passes GPU arrays directly to MPI
export BACKEND=CUDA
# distributed test on 2 × 1 and 2 × 2 (2D), 2 × 1 × 2 and 2 × 2 × 2 processes (3D)
srun -N 1 -n 2 --uenv julia/26.3:v1 --view=juliaup julia --project=test test/distributed.jl 2 1
srun -N 1 -n 4 --uenv julia/26.3:v1 --view=juliaup julia --project=test test/distributed.jl 2 2
srun -N 1 -n 4 --uenv julia/26.3:v1 --view=juliaup julia --project=test test/distributed.jl 2 1 2
srun -N 2 -n 8 --uenv julia/26.3:v1 --view=juliaup julia --project=test test/distributed.jl 2 2 2
# weak scaling on 1, 2, 4, 8 and 16 GPUs, 4 per node
for n in 1 2 4 8 16; do
    srun -N $(((n + 3) / 4)) -n $n --uenv julia/26.3:v1 --view=juliaup \
        julia --project=scripts scripts/weak_scaling.jl
done
```

Process 0 prints the results; `scripts/weak_scaling.jl` also appends them to
`results/weak_scaling_{N}d.csv`.

## Troubleshooting

- **No output for minutes:** the first run in a new environment precompiles CUDA and CairoMakie
  and compiles the GPU kernels. Precompile on the login node first (see above).
- **"attempting to remove probably stale pidfile":** a precompilation was interrupted; harmless.
- **"failed to find source of parent package":** the environment's `Manifest.toml` is
  inconsistent, e.g. after mixing Julia versions. Run `Pkg.resolve()`, or delete
  `scripts/Manifest.toml` and run `Pkg.instantiate()` again.
- **Checking that it runs on the GPU:** `typeof(s.U[1])` is a `CuArray`, and `nvidia-smi` in a
  second shell on the same node (`srun --jobid=<id> --overlap --pty bash`) shows the Julia process.
