"""
    simulate(Ux, Uy, Vx, Vy, θ, σxx, σyy, τxy, K, G, ρx, ρy, Gv, Uxr, Uyr, ixr, iyr, dx, dy, Δt, nt;
             nout, callback)

Advance the fields in place for `nt` steps of `Δt`, recording the receiver seismograms into
`Uxr`, `Uyr`; every `nout` steps and after the last one, call `callback(it, t)`.
"""
@views function simulate(
        Ux, Uy, Vx, Vy, θ, σxx, σyy, τxy, K, G, ρx, ρy, Gv, Uxr, Uyr, ixr, iyr,
        dx, dy, Δt, nt; nout, callback)
    # time loop
    t = 0.0
    for it in 1:nt
        # elastic stresses from the displacements
        # @. θ   = ...
        # @. σxx = ...
        # @. σyy = ...
        # hint: interior vertices only, τxy stays zero on the boundaries
        # @. τxy[2:end-1, 2:end-1] = ...
        # velocities from the momentum balance, using the new stresses
        # first step is a half step: V = 0 at t = 0, the velocities live at t + Δt/2
        ΔtV = it == 1 ? Δt / 2 : Δt
        # @. Vx[2:end-1, :] += ...
        # @. Vy[:, 2:end-1] += ...
        # displacements, using the new velocities
        # @. Ux += ...
        # @. Uy += ...
        t += Δt
        # record seismograms
        Uxr[it + 1] = Ux[ixr, iyr]
        Uyr[it + 1] = Uy[ixr, iyr]
        # update figures
        if it % nout == 0 || it == nt
            callback(it, t)
        end
    end
    return
end
