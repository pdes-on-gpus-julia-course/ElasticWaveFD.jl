"""
    step!(backend::Backend, s::State, m::Material, dx, dy, Δt, ΔtV, boundary = FREE_SLIP)

One time step in place: stresses from `U`, velocities advanced by `ΔtV`, displacements by `Δt`.
`backend` is the one `s` lives on; a [`Distributed`](@ref) one also exchanges the velocity halos.
`boundary` are the [`BoundaryParameters`](@ref) (free surface, absorbing layers).
Here as a generic function such that backends can specialize for their array types.
"""
function step! end

"""
    simulate(backend::Backend, s::State, m::Material, receivers, dx, dy, Δt, nt; nout, callback,
             boundary = FREE_SLIP)

Advance `s` in place for `nt` steps of `Δt`, recording each [`Receiver`](@ref) in `receivers` at
the start and after every step; every `nout` steps and after the last one, call
`callback(it, t)`. `backend` is the one `s` lives on. A process that does not own a receiver
records zeros; the traces are summed over all processes at the end. `boundary` are the
[`BoundaryParameters`](@ref) of each step.
"""
function simulate(
        backend::Backend, s::State, m::Material, receivers, dx, dy, Δt, nt; nout, callback,
        boundary::BoundaryParameters = FREE_SLIP)
    foreach(r -> record!(r, s, 0), receivers)
    t = 0.0
    for it in 1:nt
        # first step is a half step: V = 0 at t = 0, the velocities live at t + Δt/2
        ΔtV = it == 1 ? Δt / 2 : Δt
        step!(backend, s, m, dx, dy, Δt, ΔtV, boundary)
        t += Δt
        # record seismograms
        foreach(r -> record!(r, s, it), receivers)
        # callback function every nout steps (e.g. visualisation) and after the last step
        if it % nout == 0 || it == nt
            callback(it, t)
        end
    end
    foreach(r -> combine_traces!(backend, r.Ux, r.Uy), receivers)
    return
end
