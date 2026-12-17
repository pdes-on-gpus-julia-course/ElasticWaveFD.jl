"""
    setup_point_pulse(backend::Backend, n::NTuple{N, Integer}; l = (8.0, …),
                      pulse::PointPulse{N} = PointPulse(), xr = (1.5, 0.0), ttot = 7.0,
                      boundaries = Boundaries())
    setup_point_pulse(backend::Backend, n::Integer; kwargs...)

Set up the reference case ([`PointPulse`](@ref) `pulse` in a homogeneous medium) on a grid of `n`
cells with the extent `l`: fields, material properties, initial displacement and the exact
seismograms at the receiver position `xr`. The second form is the square 2D grid `(n, n)`.
With a [`Distributed`](@ref) backend, `n` are the local grid's cells and the domain is the
global grid.
The exact seismograms are those of an unbounded medium, so they are only valid until the first
boundary reflection reaches the receiver (see [`first_reflection_time`](@ref)); the defaults end
before that, for the default free-slip [`Boundaries`](@ref).

Returns `(s, m, p)`: the [`State`](@ref) `s` and [`Material`](@ref) `m` that the time step
updates and reads, on `backend`, and a named tuple `p` of what stays on the host: the
[`Receiver`](@ref) `receiver`, the exact traces `Ue[k]` at times `tr`, the `pulse`, the
[`Grid`](@ref) `grid`, the [`BoundaryParameters`](@ref) `boundary` and the scalars.
"""
function setup_point_pulse(
        backend::Backend, n::NTuple{N, Integer}; l = ntuple(_ -> 8.0, N),
        pulse::PointPulse{N} = PointPulse(), xr = (1.5, 0.0), ttot = 7.0,
        boundaries = Boundaries()) where {N}
    # homogeneous medium: density, P- and S-wave velocities (Poisson solid, vp/vs = √3)
    vp = 1.0
    vs = vp / sqrt(3)
    medium = Homogeneous(; ρ = 1.0, vp, vs)
    g = Grid(backend, n; l)
    Δt, nt = stable_time_step_size(g, vp, ttot)
    receiver = Receiver(g, xr, nt)
    boundary = boundary_parameters(boundaries, g, vp)
    # fields and homogeneous medium, on `backend`
    s = State(backend, n)
    m = Material(backend, n, medium)
    set_initial!(s, g, initial_displacement(pulse))
    # seismograms
    tr = LinRange(0, ttot, nt + 1)
    Ue = ntuple(k -> [U_exact(pulse, vp, vs, xr, t)[k] for t in tr], N)

    p = (; receiver, Ue, tr, pulse, Δt, nt, grid = g, boundary)
    return s, m, p
end

function setup_point_pulse(backend::Backend, n::Integer; kwargs...)
    return setup_point_pulse(backend, (n, n); kwargs...)
end

"""
    run_point_pulse(s, m, p; nout = p.nt, callback = (it, t) -> nothing) -> (; L2_err)
    run_point_pulse(backend::Backend, n; kwargs...) -> (; L2_err)

Advance the point pulse set up by [`setup_point_pulse`](@ref) to `ttot`, updating `s` and the
traces in `p` in place, and return the relative L2 errors `L2_err[k]` of the receiver traces
`U[k]` with respect to the exact ones. `callback(it, t)` is called every `nout` steps, e.g. for
visualisation. The second form sets up and runs in one call (`kwargs` go to the setup).
"""
function run_point_pulse(s::State, m::Material, p::NamedTuple; nout = p.nt,
        callback = (it, t) -> nothing)
    (; backend, d) = p.grid
    simulate(backend, s, m, (p.receiver,), d..., p.Δt, p.nt; nout, callback, p.boundary)
    L2_err = map((U, Ue) -> norm(U - Ue) / norm(Ue), p.receiver.U, p.Ue)
    return (; L2_err)
end

function run_point_pulse(backend::Backend, n; kwargs...)
    return run_point_pulse(setup_point_pulse(backend, n; kwargs...)...)
end

"""
    first_reflection_time(xs::NTuple{N}, xr::NTuple{N}; l = (8.0, …), vp = 1.0)

Time at which the first wave reflected from one of the free-slip boundaries of the domain
`[-l[1]/2, l[1]/2] × … × [-l[N]/2, l[N]/2]` reaches the receiver at `xr`, for a point pulse at
`xs`: the distance from the nearest mirror image of the source to the receiver, divided by the
P-wave velocity `vp`. The exact solution [`U_exact`](@ref) of the unbounded medium is only valid
at the receiver before this time.
"""
function first_reflection_time(xs::NTuple{N}, xr::NTuple{N}; l = ntuple(_ -> 8.0, N),
        vp = 1.0) where {N}
    # the source mirrored at the wall `side * l[k] / 2` of axis `k`
    mirror(k, side) = ntuple(j -> j == k ? side * l[j] - xs[j] : xs[j], N)
    images = (mirror(k, side) for k in 1:N for side in (-1, 1))
    return minimum(x -> hypot((x .- xr)...), images) / vp
end
