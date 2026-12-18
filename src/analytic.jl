"""
    dpot_dr_r(N, A, c, ε, r, t)

`(∂ϕ/∂r) / r` of the closed-form potential `ϕ = A Re[s / (s² + r²)^((N+1)/2)]`, `s = ε - i c t`,
which solves the `N`-dimensional scalar wave equation with speed `c`.
"""
function dpot_dr_r(N, A, c, ε, r, t)
    s = ε - im * c * t
    return -(N + 1) * A * real(s / (s^2 + r^2)^((N + 3) / 2))
end

"""
    U_exact(pulse::PointPulse{N}, vp, vs, x::NTuple{N, Real}, t) -> U

Exact displacement `U = ∇ϕ + ∇×(ψ a)` at the position `x` of `pulse` in an unbounded
homogeneous medium with P- and S-wave velocities `vp` and `vs`.
"""
function U_exact(pulse::PointPulse{N}, vp, vs, x::NTuple{N, Real}, t) where {N}
    (; xs, ε, Aφ, Aψ) = pulse
    rv = x .- xs
    r = sqrt(sum(abs2, rv))
    φr = dpot_dr_r(N, Aφ, vp, ε, r, t)
    ψr = dpot_dr_r(N, 1.0, vs, ε, r, t)
    return φr .* rv .+ ψr .* cross(rv, Aψ)
end
