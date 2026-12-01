"""
    setup_point_pulse(nx, ny = nx; lx = 8.0, ly = 8.0, xr = 1.5, yr = 0.0, ttot = 7.0,
                      Aφ = 0.15, Aψ = 0.15, backend = ThreadsBackend)

Set up the reference case (point pulse in a homogeneous medium) on an `nx × ny` grid: fields,
material properties, initial displacement and the exact seismograms at the receiver.
`Aφ` and `Aψ` are the amplitudes of the P and S potentials; set one of them to zero for a
pure S or pure P source.

Returns a named tuple holding all arrays and parameters, to be passed to the simulation.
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
    # initialisation
    Ux = zeros(nx+1, ny)     # x-displacement, zero on the left and right boundaries
    Uy = zeros(nx, ny+1)     # y-displacement, zero on the bottom and top boundaries
    Vx = zeros(nx+1, ny)     # x-velocity
    Vy = zeros(nx, ny+1)     # y-velocity
    θ = zeros(nx, ny)       # volumetric strain ∇⋅U
    σxx = zeros(nx, ny)       # normal stresses
    σyy = zeros(nx, ny)
    τxy = zeros(nx+1, ny+1)   # shear stress, zero on the boundaries (free slip)
    # material properties in cell centres
    ρ = fill(ρ0, nx, ny)
    G = fill(ρ0 * vs^2, nx, ny)
    K = fill(ρ0 * vp^2 - 4 / 3 * ρ0 * vs^2, nx, ny)
    # densities on the interior faces (arithmetic average), shear modulus in the interior vertices (harmonic average)
    ρx = zeros(nx-1, ny)
    ρy = zeros(nx, ny-1)
    Gv = zeros(nx-1, ny-1)
    @. ρx = 0.5 * (ρ[1:(end - 1), :] + ρ[2:end, :])
    @. ρy = 0.5 * (ρ[:, 1:(end - 1)] + ρ[:, 2:end])
    @. Gv = 4 / (
        1 / G[1:(end - 1), 1:(end - 1)] +
        1 / G[2:end, 1:(end - 1)] +
        1 / G[1:(end - 1), 2:end] +
        1 / G[2:end, 2:end]
    )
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

    Ux, Uy, Vx, Vy, θ, σxx, σyy, τxy, K, G, ρx, ρy, Gv = backend.to_device.((
        Ux, Uy, Vx, Vy, θ, σxx, σyy, τxy, K, G, ρx, ρy, Gv))

    return (; Ux, Uy, Vx, Vy, θ, σxx, σyy, τxy, K, G, ρx, ρy, Gv, Uxr, Uyr, Uxe, Uye,
        rx, ry, xc, yc, xv, yv, tr, xs, ys, xr, yr, dx, dy, Δt, nt)
end

"""
    run_point_pulse(p; nout = p.nt, callback = (it, t) -> nothing) -> (; L2_errx, L2_erry)
    run_point_pulse(nx, ny = nx; kwargs...) -> (; L2_errx, L2_erry)

Advance the point pulse set up by [`setup_point_pulse`](@ref) to `ttot`, updating the arrays
in `p` in place, and return the relative L2 errors of the receiver seismograms `Ux` and `Uy`
with respect to the exact solution. `callback(it, t)` is called every `nout` steps, e.g. for
visualisation. The second form sets up and runs in one call (`kwargs` go to the setup).
"""
function run_point_pulse(p::NamedTuple; nout = p.nt, callback = (it, t) -> nothing)
    simulate(p.Ux, p.Uy, p.Vx, p.Vy, p.θ, p.σxx, p.σyy, p.τxy, p.K, p.G, p.ρx, p.ρy, p.Gv,
        p.Uxr, p.Uyr, p.rx, p.ry, p.dx, p.dy, p.Δt, p.nt; nout, callback)
    L2_errx = norm(p.Uxr - p.Uxe) / norm(p.Uxe)
    L2_erry = norm(p.Uyr - p.Uye) / norm(p.Uye)
    return (; L2_errx, L2_erry)
end

function run_point_pulse(nx::Integer, ny::Integer = nx; backend = ThreadsBackend, kwargs...)
    return run_point_pulse(setup_point_pulse(nx, ny; backend, kwargs...))
end
