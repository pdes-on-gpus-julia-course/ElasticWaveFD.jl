# Performance and scaling

A time step reads and writes a few arrays and does only a few arithmetic operations per cell, so
its speed is limited by the memory bandwidth, not by the arithmetic. The performance is therefore
measured as an effective memory throughput and compared with the bandwidth of the hardware, as
in the course (see [References](@ref)). This page shows the measurements on one device and the
weak scaling on up to 16 GPUs of Daint.

## Effective memory throughput

```math
T_\text{eff} = \frac{A_\text{eff}}{t_\text{it}}, \qquad
A_\text{eff} = (2 \cdot 4 + 5)\, n_x n_y \cdot 8\ \text{bytes},
```

where ``t_\text{it}`` is the time per step and ``A_\text{eff}`` the data that one step has to move
at least: the displacements and velocities ``U_x``, ``U_y``, ``V_x``, ``V_y`` carry the state from
step to step and are read and written once (``2 \cdot 4``), the five material arrays ``K``,
``G``, ``1/\rho_x``, ``1/\rho_y``, ``G_v`` are only read (5). The stresses are intermediate results
and do not count. ``T_\text{eff}`` is compared with ``T_\text{peak}``, the throughput of a plain
memory copy on the same device.

The kernels move more than ``A_\text{eff}``, because they write the stresses and read them again
in the next kernel:

| Kernel | Reads | Writes | Arrays |
|---|---|---|---|
| stresses | ``U_x``, ``U_y``, ``K``, ``G``, ``G_v`` | ``\sigma_{xx}``, ``\sigma_{yy}``, ``\tau_{xy}`` | 8 |
| velocities | ``\sigma_{xx}``, ``\sigma_{yy}``, ``\tau_{xy}``, ``1/\rho_x``, ``1/\rho_y``, ``V_x``, ``V_y`` | ``V_x``, ``V_y`` | 9 |
| displacements (×2) | ``U_x``, ``V_x`` / ``U_y``, ``V_y`` | ``U_x`` / ``U_y`` | 6 |
| **total** | | | **23** |

So even at the full memory bandwidth, ``T_\text{eff}/T_\text{peak}`` is at most
``13/23 \approx 0.57``.

## One device

On one NVIDIA GH200 of Daint (``T_\text{peak} = 3.43`` TB/s), `scripts/performance.jl`:

| Grid | ``t_\text{it}`` [ms] | ``T_\text{eff}`` [GB/s] | ``T_\text{eff}/T_\text{peak}`` |
|---|---|---|---|
| ``256^2``  | 0.049 | 138  | 0.04 |
| ``512^2``  | 0.054 | 508  | 0.15 |
| ``1024^2`` | 0.103 | 1057 | 0.31 |
| ``2048^2`` | 0.272 | 1603 | 0.47 |
| ``8194^2`` | 3.757 | 1859 | **0.54** |

The last row is from the weak-scaling script on one GPU. Small grids do not give the GPU enough
work to hide the latency of its memory; from about ``2048^2`` on, it runs at a constant fraction
of its bandwidth. ``0.54`` of the bound ``0.57`` means that the GPU moves the data that the kernels
actually read and write at about 95 % of its bandwidth.

Two optimisations of the kernels brought ``T_\text{eff}/T_\text{peak}`` from 0.45 to 0.54 at
``8194^2``: the volumetric strain ``\theta = \nabla\cdot\boldsymbol U`` is no longer stored but
computed where it is needed, and the normal and shear stresses are computed in one kernel, which
reads ``U_x`` and ``U_y`` once instead of twice.

| Kernels | Arrays moved | ``t_\text{it}`` [ms] | ``T_\text{eff}/T_\text{peak}`` |
|---|---|---|---|
| 5 kernels, ``\theta`` stored | 26 | 4.47 | 0.45 |
| ``\theta`` computed, stresses fused | 23 | 3.76 | 0.54 |

On the CPU of a laptop with 8 threads (``T_\text{peak} = 212`` GB/s), the same script gives
``T_\text{eff}/T_\text{peak}`` from 0.14 at ``256^2`` to 0.25 at ``2048^2``.

## Weak scaling on Daint

With a [`Distributed`](@ref) backend, ImplicitGlobalGrid.jl splits the domain into one local grid
per process, and every time step exchanges the velocities on the boundaries of the local grids
(the halos) with the neighbouring processes. For weak scaling, every GPU keeps the same local
grid of ``8194^2`` cells, so that the global grid grows with the number of GPUs: from
``8194^2`` cells on one GPU to about ``32770^2`` cells (``1.07 \cdot 10^9``) on 16 GPUs. Ideally,
the time per step stays the same. The parallel efficiency is
``t_\text{it}(1) / t_\text{it}(N)``.

![Weak scaling on Daint: parallel efficiency and total effective throughput against the number of GPUs](assets/weak_scaling.png)

| GPUs | Nodes | with hiding, (16, 3) | without hiding |
|---|---|---|---|
| 1  | 1 | 100.0 % | 100.0 % |
| 2  | 1 | 99.3 %  | 95.9 % |
| 4  | 1 | 98.9 %  | 94.0 % |
| 8  | 2 | 98.8 %  | 91.5 % |
| 16 | 4 | 98.8 %  | 91.5 % |

**Hiding the communication.** The halo exchange only needs the velocities near the boundaries of
the local grid. With `hide_communication` (the default of [`Distributed`](@ref)), the velocity
update first computes boundary strips of 16 cells in ``x`` and 3 in ``y``, then exchanges the
halos while the interior is computed in a second GPU stream. The communication, about 0.35 ms per
step, then runs behind about 3.5 ms of computation and is almost completely hidden: the
efficiency stays at 98.8 % up to 16 GPUs on 4 nodes, against 91.5 % without hiding. The widths
of the strips, ``(8, 3)``, ``(16, 3)`` or ``(32, 3)``, make no difference. Together, the 16 GPUs
reach ``N \cdot T_\text{eff} \approx 29`` TB/s.

## Reproducing the measurements

On Daint, as described in [Running on Daint (CSCS)](@ref):

```bash
# one GPU
srun -n 1 --gpus-per-task=1 julia --project=scripts scripts/performance.jl
# weak scaling on 1 to 16 GPUs, 4 per node
for n in 1 2 4 8 16; do
    srun -N $(((n + 3) / 4)) -n $n --gpus-per-task=1 julia --project=scripts scripts/weak_scaling.jl
done
```

`scripts/weak_scaling.jl` times 200 steps after 10 warm-up steps on every process, takes the time
of the slowest process (all processes wait for it in the next halo exchange) and appends it to
`results/weak_scaling.csv`, once for each strip width and once without hiding. The table and the
figure above take the faster of two runs of each configuration.

!!! note "Measured before the boundary conditions"
    The measurements were made on 7 December 2026, before the free surface and the absorbing
    layers were added (see [Boundary conditions](@ref)). Since then, the velocity kernel also
    evaluates the damping rate of the absorbing layers, which costs a few arithmetic operations
    but no memory traffic. Run the scripts again for numbers of the current version.
