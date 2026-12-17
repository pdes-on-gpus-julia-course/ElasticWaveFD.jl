"""
    PointPulse(; xs = (-1.5, 0.0), ε = 0.3, Aφ = 0.15, Aψ = 0.15)

Point pulse of width `ε` at `xs` in a medium at rest. In 2D, its initial displacement is
`U = ∇φ + ∇×(ψ e_z)`, with the P and S potentials `φ = Aφ ε / (r² + ε²)^(3/2)` and `ψ` (the
same with `Aψ`). Set `Aφ` or `Aψ` to zero for a pure S or a pure P source.
"""
struct PointPulse{N}
    xs::NTuple{N, Float64}
    ε::Float64
    Aφ::Float64
    Aψ::Float64
end

function PointPulse(; xs = (-1.5, 0.0), ε = 0.3, Aφ = 0.15, Aψ = 0.15)
    return PointPulse{length(xs)}(xs, ε, Aφ, Aψ)
end

"""
    initial_displacement(pulse::PointPulse{2}) -> U0

Initial displacement of `pulse` as a function of the position, `U0(x, y) -> (Ux, Uy)`.
"""
function initial_displacement(pulse::PointPulse{2})
    (; ε, Aφ, Aψ) = pulse
    xs, ys = pulse.xs
    return (x, y) -> (
        -3ε * (Aφ * (x - xs) + Aψ * (y - ys)) / ((x - xs)^2 + (y - ys)^2 + ε^2)^(5 / 2),
        -3ε * (Aφ * (y - ys) - Aψ * (x - xs)) / ((x - xs)^2 + (y - ys)^2 + ε^2)^(5 / 2))
end
