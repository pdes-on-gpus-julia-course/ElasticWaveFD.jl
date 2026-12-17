"""
    dpot_dr_r(A, c, ε, r, t)

`(∂ϕ/∂r) / r` of the closed-form potential `ϕ = A Re[s / (s² + r²)^(3/2)]`, `s = ε - i c t`,
which solves the 2D scalar wave equation with speed `c`.
"""
function dpot_dr_r(A, c, ε, r, t)
    s = ε - im * c * t
    return -3A * real(s / (s^2 + r^2)^(5 / 2))
end

"""
    U_exact(pulse::PointPulse{2}, vp, vs, x::NTuple{2, Real}, t) -> (Ux, Uy)

Exact displacement `U = ∇ϕ + ∇×(ψ e_z)` at the position `x` of `pulse` in an unbounded
homogeneous medium with P- and S-wave velocities `vp` and `vs`.
"""
function U_exact(pulse::PointPulse{2}, vp, vs, x::NTuple{2, Real}, t)
    (; ε, Aφ, Aψ) = pulse
    rx, ry = x .- pulse.xs
    r = sqrt(rx^2 + ry^2)
    φr = dpot_dr_r(Aφ, vp, ε, r, t)
    ψr = dpot_dr_r(Aψ, vs, ε, r, t)
    return φr * rx + ψr * ry, φr * ry - ψr * rx
end
