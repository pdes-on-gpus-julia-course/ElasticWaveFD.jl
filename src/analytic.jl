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
    U_exact(xs, ys, vp, vs, Aφ, Aψ, ε, x, y, t) -> (Ux, Uy)

Exact displacement `U = ∇ϕ + ∇×(ψ e_z)` of a point pulse located at (xs,ys) in a homogeneous medium.
"""
function U_exact(xs, ys, vp, vs, Aφ, Aψ, ε, x, y, t)
    rx, ry = x - xs, y - ys
    r = sqrt(rx^2 + ry^2)
    φr = dpot_dr_r(Aφ, vp, ε, r, t)
    ψr = dpot_dr_r(Aψ, vs, ε, r, t)
    return φr * rx + ψr * ry, φr * ry - ψr * rx
end
