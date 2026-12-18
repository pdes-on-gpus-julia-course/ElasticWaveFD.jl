# Performance and scaling

A time step reads and writes a few arrays and does only a few arithmetic operations per cell, so
its speed is limited by the memory bandwidth, not by the arithmetic. The performance is therefore
measured as an effective memory throughput and compared with the bandwidth of the hardware, as
in the course (see [References](@ref)). This page shows the measurements on one device and the
weak scaling on up to 16 GPUs of Daint in 2D and 3D.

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
memory copy on the same device. In 3D, ``A_\text{eff} = (2 \cdot 6 + 8)\, n_x n_y n_z \cdot 8``
bytes (see [3D](@ref)). The 2D case is explained here.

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

On one NVIDIA GH200 of Daint (``T_\text{peak} = 3.35`` TB/s), `scripts/performance.jl`:

| Grid | ``t_\text{it}`` [ms] | ``T_\text{eff}`` [GB/s] | ``T_\text{eff}/T_\text{peak}`` |
|---|---|---|---|
| ``256^2``  | 0.042 | 162  | 0.05 |
| ``512^2``  | 0.048 | 571  | 0.17 |
| ``1024^2`` | 0.095 | 1154 | 0.34 |
| ``2048^2`` | 0.259 | 1683 | 0.50 |
| ``8194^2`` | 3.739 | 1868 | **0.56** |

The last row is from the weak-scaling script on one GPU. Small grids do not give the GPU enough
work to hide the latency of its memory; from about ``2048^2`` on, it runs at a constant fraction
of its bandwidth. ``0.56`` of the bound ``0.57`` means that the GPU moves the data that the kernels
actually read and write at about 98 % of its bandwidth.

Two optimisations of the kernels brought ``T_\text{eff}/T_\text{peak}`` from 0.45 to 0.54 at
``8194^2`` (measured on 7 December 2026, with ``T_\text{peak} = 3.43`` TB/s): the volumetric strain ``\theta = \nabla\cdot\boldsymbol U`` is no longer stored but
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
| 2  | 1 | 98.6 %  | 96.0 % |
| 4  | 1 | 98.5 %  | 94.5 % |
| 8  | 2 | 98.3 %  | 93.3 % |
| 16 | 4 | 98.1 %  | 92.5 % |

**Hiding the communication.** The halo exchange only needs the velocities near the boundaries of
the local grid. With `hide_communication` (the default of [`Distributed`](@ref)), the velocity
update first computes boundary strips of 16 cells in ``x`` and 3 in ``y``, then exchanges the
halos while the interior is computed in a second GPU stream. The communication, about 0.3 ms per
step on 16 GPUs, then runs behind about 3.7 ms of computation and is almost completely hidden:
the efficiency stays at 98.1 % up to 16 GPUs on 4 nodes, against 92.5 % without hiding. The
widths of the strips, ``(8, 3)``, ``(16, 3)`` or ``(32, 3)``, make no difference (98.0 to
98.6 % on 16 GPUs). Together, the 16 GPUs
reach ``N \cdot T_\text{eff} \approx 29`` TB/s.

## 3D

In 3D, a step has to move at least 20 arrays per cell: the six displacements and velocities
``U_x``, ``U_y``, ``U_z``, ``V_x``, ``V_y``, ``V_z``, read and written (``2 \cdot 6``), and eight
material arrays, only read (``K``, ``G``, three ``1/\rho`` and three ``G_v``). The kernels move 38:
14 for the stresses, 15 for the velocities and 9 for the displacements. The bound is therefore
``20/38 \approx 0.53``, a bit lower than in 2D.

On one GH200 (``T_\text{peak} = 3.39`` TB/s), `scripts/performance.jl 3`:

| Grid | ``t_\text{it}`` [ms] | ``T_\text{eff}`` [GB/s] | ``T_\text{eff}/T_\text{peak}`` |
|---|---|---|---|
| ``64^3``  | 0.072  | 579  | 0.17 |
| ``128^3`` | 0.245  | 1371 | 0.40 |
| ``256^3`` | 1.584  | 1695 | 0.50 |
| ``512^3`` | 12.470 | 1722 | **0.51** |

At ``512^3``, ``0.51`` of the bound ``0.53`` is about 97 % of the bandwidth, almost as in 2D
(98 %). Small grids leave the GPU idle even more than in 2D.

For the weak scaling, every GPU has ``512^3`` cells,on process grids from ``2 \times 1 \times 1`` to ``4 \times 2 \times 2``:

![Weak scaling in 3D on Daint: parallel efficiency and total effective throughput against the number of GPUs](assets/weak_scaling_3d.png)

| GPUs | Nodes | with hiding, (16, 3, 3) | without hiding |
|---|---|---|---|
| 1  | 1 | 100.0 % | 100.0 % |
| 2  | 1 | 98.8 %  | 97.3 % |
| 4  | 1 | 97.9 %  | 94.4 % |
| 8  | 2 | 97.7 %  | 88.1 % |
| 16 | 4 | 97.4 %  | 85.4 % |

In 3D, every GPU exchanges whole faces of ``512^2`` cells with up to six neighbours, instead of
lines with up to four. Without hiding, the efficiency drops to 85.4 %.Hidden behind the interior
update the efficiency stays at 97.4 %; the 16 GPUs reach ``N \cdot T_\text{eff} \approx 26`` TB/s.
The default ``(16, 3, 3)`` is the best of the three.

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

For 3D, give both scripts the argument `3` (`scripts/performance.jl 3`,
`scripts/weak_scaling.jl 3`); the weak scaling then appends to `results/weak_scaling_3d.csv`.

`scripts/weak_scaling.jl` times 200 steps after 10 warm-up steps on every process, takes the time
of the slowest process (all processes wait for it in the next halo exchange) and appends it to
`results/weak_scaling_{N}d.csv`, once for each strip width and once without hiding.
