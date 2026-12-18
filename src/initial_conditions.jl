"""
    PointPulse(; xs = (-1.5, 0.0), ε = 0.3, Aφ = 0.15, Aψ = 0.15)

Point pulse of width `ε` at `xs` in an `N`-dimensional medium at rest. Its initial displacement
is `U = ∇φ + ∇×(ψ a)`, with the P and S potentials `φ = Aφ ε / (r² + ε²)^((N+1)/2)` and `ψ` (the
same with amplitude 1), and the rotation axis `a = Aψ e_z` in 2D, the 3-tuple `a = Aψ` in 3D. Set
`Aφ` or `Aψ` to zero for a pure S or a pure P source. The defaults are 2D; in 3D, give `xs` and
`Aψ` with three components:

```julia
PointPulse(; xs = (0.0, 0.0, 0.0), Aψ = (0.0, 0.1, 0.1))
```
"""
struct PointPulse{N, T}
    xs::NTuple{N, Float64}
    ε::Float64
    Aφ::Float64
    Aψ::T
end

# `Aψ` as stored: the e_z component in 2D, the axis in 3D
rotation_axis(::NTuple{2, Real}, Aψ::Real) = Float64(Aψ)
rotation_axis(::NTuple{3, Real}, Aψ::NTuple{3, Real}) = Float64.(Aψ)
function rotation_axis(xs, Aψ)
    throw(ArgumentError("need Aψ as a number in 2D, a 3-tuple in 3D; got xs = $xs, Aψ = $Aψ"))
end

function PointPulse(; xs = (-1.5, 0.0), ε = 0.3, Aφ = 0.15, Aψ = 0.15)
    return PointPulse(Float64.(xs), Float64(ε), Float64(Aφ), rotation_axis(xs, Aψ))
end

"""
    initial_displacement(pulse::PointPulse{N}) -> U0

Initial displacement of `pulse` as a function of the position, `U0(x...) -> U` with `N`
coordinates and components.
"""
function initial_displacement(pulse::PointPulse{N}) where {N}
    (; xs, ε, Aφ, Aψ) = pulse
    return function (x...)
        r = x .- xs
        return -(N + 1) * ε .* (Aφ .* r .+ cross(r, Aψ)) ./
               (sum(abs2, r) + ε^2)^((N + 3) / 2)
    end
end
