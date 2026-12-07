"""
    Homogeneous(ρ, K, G)
    Homogeneous(; ρ = 1.0, vp = 1.0, vs = vp / √3)

Homogeneous medium of density `ρ`, bulk modulus `K` and shear modulus `G`, with `ρ, K > 0`
and `G ≥ 0` (else an `ArgumentError`). The keyword form takes the P- and S-wave velocities
instead: `G = ρvs²`, `K = ρvp² - 4G/3`.

A medium is called as `medium(x, y) -> (; ρ, K, G)`, the properties at `(x, y)`; see
[`Material`](@ref).
"""
struct Homogeneous
    ρ::Float64
    K::Float64
    G::Float64
    function Homogeneous(ρ, K, G)
        ρ > 0 && K > 0 && G ≥ 0 ||
            throw(ArgumentError("need ρ > 0, K > 0, G ≥ 0; got ρ = $ρ, K = $K, G = $G"))
        return new(ρ, K, G)
    end
end

function Homogeneous(; ρ = 1.0, vp = 1.0, vs = vp / sqrt(3))
    return Homogeneous(ρ, ρ * vp^2 - 4 / 3 * ρ * vs^2, ρ * vs^2)
end

(m::Homogeneous)(x, y) = (; m.ρ, m.K, m.G)
