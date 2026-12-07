"""
    setup_point_pulse(backend::Backend, nx, ny = nx; lx = 8.0, ly = 8.0, xs = -1.5, ys = 0.0,
                      xr = 1.5, yr = 0.0, ttot = 7.0, Aφ = 0.15, Aψ = 0.15)

Set up the reference case (point pulse in a homogeneous medium) on an `nx × ny` grid: fields,
material properties, initial displacement and the exact seismograms at the receiver. With a
[`Distributed`](@ref) backend, `nx × ny` are the local grid's cells and the domain is the global
grid.
The source is at `(xs, ys)`, the receiver at `(xr, yr)`. `Aφ` and `Aψ` are the amplitudes of the
P and S potentials; set one of them to zero for a pure S or pure P source.
The exact seismograms are those of an unbounded medium, so they are only valid until the first
boundary reflection reaches the receiver (see [`first_reflection_time`](@ref)); the defaults end
before that.

Returns `(s, m, p)`: the [`State`](@ref) `s` and [`Material`](@ref) `m` that the time step
updates and reads, on `backend`, and a named tuple `p` of what stays on the host: the receiver
traces `Uxr`, `Uyr` and stencils `rx`, `ry` (`nothing` where another process owns the receiver),
the exact traces `Uxe`, `Uye` at times `tr`, the local grid coordinates, the `backend` and the
scalars.
"""
function setup_point_pulse(backend::Backend, nx, ny = nx; lx = 8.0, ly = 8.0, xs = -1.5,
        ys = 0.0, xr = 1.5, yr = 0.0, ttot = 7.0, Aφ = 0.15, Aψ = 0.15)
    # homogeneous medium: density, P- and S-wave velocities (Poisson solid, vp/vs = √3)
    ρ0 = 1.0
    vp = 1.0
    vs = vp / sqrt(3)
    # source: P and S potentials φ = Aφ ε / (r² + ε²)^(3/2), same for ψ, U = ∇φ + ∇×ψ, at rest at t = 0
    ε = 0.3             # pulse width
    # global grid, and this process's part of it
    (; offset, nglobal, owned) = partition(backend, nx, ny)
    nxg, nyg = nglobal
    dx = lx / nxg
    dy = ly / nyg
    xcg = LinRange(-lx/2+dx/2, lx/2-dx/2, nxg)
    ycg = LinRange(-ly/2+dy/2, ly/2-dy/2, nyg)
    xvg = LinRange(-lx/2, lx/2, nxg+1)
    yvg = LinRange(-ly/2, ly/2, nyg+1)
    ix, iy = offset[1] .+ (1:nx), offset[2] .+ (1:ny)
    xc, yc = xcg[ix], ycg[iy]
    xv, yv = xvg[ix[1]:(ix[end] + 1)], yvg[iy[1]:(iy[end] + 1)]
    # time step: CFL condition of the staggered grid scheme, total time divided in equal steps
    Δt = 1 / (vp * sqrt(1 / dx^2 + 1 / dy^2)) / 1.1
    nt = ceil(Int, ttot / Δt)
    Δt = ttot / nt
    # receiver: stencil for the bilinear interpolation to get values at the exact receiver position (xr, yr) from the grid values
    # (stencil (i, j) belongs to the owner of cell (i, j))
    function local_stencil(xg, yg)
        i, j, wx, wy = receiver_stencil(xg, yg, xr, yr)
        i, j = i - offset[1], j - offset[2]
        return i in owned[1] && j in owned[2] ? (i, j, wx, wy) : nothing
    end
    rx = local_stencil(xvg, ycg)
    ry = local_stencil(xcg, yvg)
    # fields and homogeneous medium, on `backend`
    s = State(backend, nx, ny)
    m = Material(backend, nx, ny, ρ0, vp, vs)
    (; Ux, Uy) = s

    # initial conditions: gradient and curl of the potentials, velocities are zero
    @. Ux = -3ε * (Aφ * (xv - xs) + Aψ * (yc' - ys)) /
            ((xv - xs)^2 + (yc' - ys)^2 + ε^2)^(5 / 2)
    @. Uy = -3ε * (Aφ * (yv' - ys) - Aψ * (xc - xs)) /
            ((xc - xs)^2 + (yv' - ys)^2 + ε^2)^(5 / 2)
    # seismograms
    tr = LinRange(0, ttot, nt + 1)
    Uxr = fill(NaN, nt + 1)
    Uyr = fill(NaN, nt + 1)
    Uxe = [U_exact(xs, ys, vp, vs, Aφ, Aψ, ε, xr, yr, t)[1] for t in tr]
    Uye = [U_exact(xs, ys, vp, vs, Aφ, Aψ, ε, xr, yr, t)[2] for t in tr]
    Uxr[1] = bilinear_interp(Ux, rx)
    Uyr[1] = bilinear_interp(Uy, ry)

    p = (; Uxr, Uyr, Uxe, Uye, rx, ry, xc, yc, xv, yv, tr, xs, ys, xr, yr, dx, dy, Δt, nt,
        backend)
    return s, m, p
end

"""
    run_point_pulse(s, m, p; nout = p.nt, callback = (it, t) -> nothing) -> (; L2_errx, L2_erry)
    run_point_pulse(backend::Backend, nx, ny = nx; kwargs...) -> (; L2_errx, L2_erry)

Advance the point pulse set up by [`setup_point_pulse`](@ref) to `ttot`, updating `s` and the
traces in `p` in place, and return the relative L2 errors of the receiver seismograms `Ux` and `Uy`
with respect to the exact solution. `callback(it, t)` is called every `nout` steps, e.g. for
visualisation. The second form sets up and runs in one call (`kwargs` go to the setup).
"""
function run_point_pulse(s::State, m::Material, p::NamedTuple; nout = p.nt,
        callback = (it, t) -> nothing)
    simulate(p.backend, s, m, p.Uxr, p.Uyr, p.rx, p.ry, p.dx, p.dy, p.Δt, p.nt; nout,
        callback)
    L2_errx = norm(p.Uxr - p.Uxe) / norm(p.Uxe)
    L2_erry = norm(p.Uyr - p.Uye) / norm(p.Uye)
    return (; L2_errx, L2_erry)
end

function run_point_pulse(backend::Backend, nx::Integer, ny::Integer = nx; kwargs...)
    return run_point_pulse(setup_point_pulse(backend, nx, ny; kwargs...)...)
end

"""
    first_reflection_time(xs, ys, xr, yr; lx = 8.0, ly = 8.0, vp = 1.0)

Time at which the first wave reflected from one of the four free-slip boundaries of the domain
`[-lx/2, lx/2] × [-ly/2, ly/2]` reaches the receiver `(xr, yr)`, for a point pulse at `(xs, ys)`:
the distance from the nearest mirror image of the source to the receiver, divided by the P-wave
velocity `vp`. The exact solution [`U_exact`](@ref) of the unbounded medium is only valid at the
receiver before this time.
"""
function first_reflection_time(xs, ys, xr, yr; lx = 8.0, ly = 8.0, vp = 1.0)
    mirrored_images = ((-lx - xs, ys), (lx - xs, ys), (xs, -ly - ys), (xs, ly - ys))
    return minimum(hypot(xi - xr, yi - yr) for (xi, yi) in mirrored_images) / vp
end
