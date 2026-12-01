"""
    setup_point_pulse(nx, ny = nx; lx = 8.0, ly = 8.0, xr = 1.5, yr = 0.0, ttot = 7.0,
                      Aφ = 0.15, Aψ = 0.15, backend = ThreadsBackend)

Set up the reference case (point pulse in a homogeneous medium) on an `nx × ny` grid: fields,
material properties, initial displacement and the exact seismograms at the receiver.
`Aφ` and `Aψ` are the amplitudes of the P and S potentials; set one of them to zero for a
pure S or pure P source.

Returns `(s, m, p)`: the [`State`](@ref) `s` and [`Material`](@ref) `m` that the time step
updates and reads, on `backend`, and a named tuple `p` of what stays on the host: the receiver
traces `Uxr`, `Uyr` and stencils `rx`, `ry`, the exact traces `Uxe`, `Uye` at times `tr`, the grid
coordinates and the scalars.
"""
function setup_point_pulse(nx, ny = nx; lx = 8.0, ly = 8.0, xr = 1.5, yr = 0.0, ttot = 7.0,
        Aφ = 0.15, Aψ = 0.15, backend = ThreadsBackend)
    # homogeneous medium: density, P- and S-wave velocities (Poisson solid, vp/vs = √3)
    ρ0 = 1.0
    vp = 1.0
    vs = vp / sqrt(3)
    # source: P and S potentials φ = Aφ ε / (r² + ε²)^(3/2), same for ψ, U = ∇φ + ∇×ψ, at rest at t = 0
    ε = 0.3             # pulse width
    xs = -1.5            # source position
    ys = 0.0
    # grid
    dx = lx / nx
    dy = ly / ny
    xc = LinRange(-lx/2+dx/2, lx/2-dx/2, nx)
    yc = LinRange(-ly/2+dy/2, ly/2-dy/2, ny)
    xv = LinRange(-lx/2, lx/2, nx+1)
    yv = LinRange(-ly/2, ly/2, ny+1)
    # time step: CFL condition of the staggered grid scheme, total time divided in equal steps
    Δt = 1 / (vp * sqrt(1 / dx^2 + 1 / dy^2)) / 1.1
    nt = ceil(Int, ttot / Δt)
    Δt = ttot / nt
    # receiver: stencil for the bilinear interpolation to get values at the exact receiver position (xr, yr) from the grid values
    rx = receiver_stencil(xv, yc, xr, yr)
    ry = receiver_stencil(xc, yv, xr, yr)
    # fields and homogeneous medium
    s = State(nx, ny)
    m = Material(fill(ρ0, nx, ny), vp, vs)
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

    p = (; Uxr, Uyr, Uxe, Uye, rx, ry, xc, yc, xv, yv, tr, xs, ys, xr, yr, dx, dy, Δt, nt)
    return backend.to_device(s), backend.to_device(m), p
end

"""
    run_point_pulse(s, m, p; nout = p.nt, callback = (it, t) -> nothing) -> (; L2_errx, L2_erry)
    run_point_pulse(nx, ny = nx; kwargs...) -> (; L2_errx, L2_erry)

Advance the point pulse set up by [`setup_point_pulse`](@ref) to `ttot`, updating `s` and the
traces in `p` in place, and return the relative L2 errors of the receiver seismograms `Ux` and `Uy`
with respect to the exact solution. `callback(it, t)` is called every `nout` steps, e.g. for
visualisation. The second form sets up and runs in one call (`kwargs` go to the setup).
"""
function run_point_pulse(s::State, m::Material, p::NamedTuple; nout = p.nt,
        callback = (it, t) -> nothing)
    simulate(s, m, p.Uxr, p.Uyr, p.rx, p.ry, p.dx, p.dy, p.Δt, p.nt; nout, callback)
    L2_errx = norm(p.Uxr - p.Uxe) / norm(p.Uxe)
    L2_erry = norm(p.Uyr - p.Uye) / norm(p.Uye)
    return (; L2_errx, L2_erry)
end

function run_point_pulse(nx::Integer, ny::Integer = nx; backend = ThreadsBackend, kwargs...)
    return run_point_pulse(setup_point_pulse(nx, ny; backend, kwargs...)...)
end
