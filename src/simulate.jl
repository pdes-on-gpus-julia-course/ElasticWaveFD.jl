"""
    simulate(Ux, Uy, Vx, Vy, θ, σxx, σyy, τxy, K, G, ρx, ρy, Gv, Uxr, Uyr, rx, ry, dx, dy, Δt, nt;
             nout, callback)

Advance the fields in place for `nt` steps of `Δt`, recording the receiver seismograms into
`Uxr`, `Uyr`; every `nout` steps and after the last one, call `callback(it, t)`.
"""
@views function simulate(
        Ux, Uy, Vx, Vy, θ, σxx, σyy, τxy, K, G, ρx, ρy, Gv, Uxr, Uyr, rx, ry,
        dx, dy, Δt, nt; nout, callback)
    # time loop
    t = 0.0
    for it in 1:nt
        # elastic stresses from the displacements
        @. θ = (Ux[2:end, :] - Ux[1:(end - 1), :]) / dx +
               (Uy[:, 2:end] - Uy[:, 1:(end - 1)]) / dy
        @. σxx = K * θ + 2 * G * ((Ux[2:end, :] - Ux[1:(end - 1), :]) / dx - θ / 3)
        @. σyy = K * θ + 2 * G * ((Uy[:, 2:end] - Uy[:, 1:(end - 1)]) / dy - θ / 3)
        @. τxy[2:(end - 1), 2:(end - 1)] = Gv * (
            (Ux[2:(end - 1), 2:end] - Ux[2:(end - 1), 1:(end - 1)]) / dy +
            (Uy[2:end, 2:(end - 1)] - Uy[1:(end - 1), 2:(end - 1)]) / dx
        )
        # velocities from the momentum balance, using the new stresses
        # first step is a half step: V = 0 at t = 0, the velocities live at t + Δt/2
        ΔtV = it == 1 ? Δt / 2 : Δt
        @. Vx[2:(end - 1), :] += ΔtV * (
            (σxx[2:end, :] - σxx[1:(end - 1), :]) / dx +
            (τxy[2:(end - 1), 2:end] - τxy[2:(end - 1), 1:(end - 1)]) / dy
        ) / ρx
        @. Vy[:, 2:(end - 1)] += ΔtV * (
            (σyy[:, 2:end] - σyy[:, 1:(end - 1)]) / dy +
            (τxy[2:end, 2:(end - 1)] - τxy[1:(end - 1), 2:(end - 1)]) / dx
        ) / ρy
        # displacements, using the new velocities
        @. Ux += Δt * Vx
        @. Uy += Δt * Vy
        t += Δt
        # record seismograms
        Uxr[it + 1] = bilinear_interp(Ux, rx)
        Uyr[it + 1] = bilinear_interp(Uy, ry)
        # callback function every nout steps (e.g. visualisation) and after the last step
        if it % nout == 0 || it == nt
            callback(it, t)
        end
    end
    return
end
