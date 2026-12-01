"""
    step!(s::State, m::Material, dx, dy, Δt, ΔtV)

One time step in place: stresses from `U`, velocities advanced by `ΔtV`, displacements by `Δt`.
Here as a generic function such that backends can specialize for their array types.
"""
function step! end

"""
    simulate(s::State, m::Material, Uxr, Uyr, rx, ry, dx, dy, Δt, nt; nout, callback)

Advance `s` in place for `nt` steps of `Δt`, recording the receiver seismograms into `Uxr`, `Uyr`;
every `nout` steps and after the last one, call `callback(it, t)`.
"""
function simulate(s::State, m::Material, Uxr, Uyr, rx, ry, dx, dy, Δt, nt; nout, callback)
    # time loop
    t = 0.0
    for it in 1:nt
        # first step is a half step: V = 0 at t = 0, the velocities live at t + Δt/2
        ΔtV = it == 1 ? Δt / 2 : Δt
        step!(s, m, dx, dy, Δt, ΔtV)
        t += Δt
        # record seismograms
        Uxr[it + 1] = bilinear_interp(s.Ux, rx)
        Uyr[it + 1] = bilinear_interp(s.Uy, ry)
        # callback function every nout steps (e.g. visualisation) and after the last step
        if it % nout == 0 || it == nt
            callback(it, t)
        end
    end
    return
end
