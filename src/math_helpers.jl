# `A` without its last (lo) or first (hi) entry along axis `k`.
lo(A, k) = selectdim(A, k, 1:(size(A, k) - 1))
hi(A, k) = selectdim(A, k, 2:size(A, k))

inner(A, k) = selectdim(A, k, 2:(size(A, k) - 1)) # A without first and last entry along k
top(A) = selectdim(A, ndims(A), size(A, ndims(A)))

# Cross product `r × a`.
function cross(r::NTuple{3}, a::NTuple{3})
    return (r[2] * a[3] - r[3] * a[2],
        r[3] * a[1] - r[1] * a[3],
        r[1] * a[2] - r[2] * a[1])
end
# In 2D, `a = a e_z` is normal to the plane, so `r × a` lies in the plane.
cross(r::NTuple{2}, a::Real) = (a * r[2], -a * r[1])

"""
    divergence(U::NTuple{N}, d::NTuple{N, Real}) -> θ

Discrete divergence `∇⋅U = Σₖ ∂U[k]/∂xₖ` of the staggered displacement field, located in the
cell centres. This is the volumetric strain, the P-wave part of the motion.
"""
function divergence(U::NTuple{N}, d::NTuple{N, Real}) where {N}
    return sum(ntuple(k -> (hi(U[k], k) .- lo(U[k], k)) ./ d[k], N))
end

"""
    curl(U::NTuple{2}, d::NTuple{2, Real}) -> ω

Discrete curl `(∇×U) = ∂Uy/∂x - ∂Ux/∂y` of the staggered displacement field, located in the
interior vertices (`(nx-1) × (ny-1)`). This is the rotation, the S-wave part of the motion.
"""
@views function curl((Ux, Uy)::NTuple{2}, (dx, dy)::NTuple{2, Real})
    return @. (Uy[2:end, 2:(end - 1)] - Uy[1:(end - 1), 2:(end - 1)]) / dx -
              (Ux[2:(end - 1), 2:end] - Ux[2:(end - 1), 1:(end - 1)]) / dy
end

"""
    norm_L2(A, d)

Helper function to compute the discrete L2 norm `√(∫ A² dA)` of a grid function with cell size `d`. This is used
to compare the curl and the divergence which live on grids of different size (centres, vertices).
"""
norm_L2(A, d) = sqrt(prod(d)) * norm(A)

"""
    energy(s::State{N}, m::Material{N}, g::Grid{N}) -> (; E, Ek, Ep)

Total energy `E = ∫ ½ρ|V|² + ½ σ:ε dV` of the state `s` in the medium `m` on the grid `g`.

- `Ek`: kinetic energy `½ρ Σₖ V[k]²`, with `V[k]` on the interior faces normal to axis `k`, and
  on the top faces of a free surface (half a cell; zero for a free-slip wall).
- `Ep`: elastic energy `½ σ:ε` of the current displacement `U`. With Hooke's law this is
  `½[Kθ² + 2G(Σₖ εₖₖ² - θ²/3)]` in the cell centres plus `½ G γᵢⱼ²` on the interior edges of
  each axis pair `(i, j)` in `shear_axes`, where `θ = ∇⋅U` and `γᵢⱼ = ∂Uᵢ/∂xⱼ + ∂Uⱼ/∂xᵢ = 2εᵢⱼ`.
- `E = Ek + Ep`.
"""
function energy(s::State{N}, m::Material{N}, g::Grid{N}) where {N}
    _d = 1 ./ g.d
    (; U, V) = s
    (; K, G) = m
    # kinetic energy
    Ek = 0.5 * sum(k -> sum(inner(V[k], k) .^ 2 ./ m._ρ[k]), 1:N)

    Ek += 0.25 * sum(top(V[N]) .^ 2 ./ top(m._ρ[N]))
    # normal strains in the centres and shear strains on the interior edges
    ε = ntuple(k -> (hi(U[k], k) .- lo(U[k], k)) .* _d[k], N)
    θ = sum(ε)
    γ = map(shear_axes(Val(N))) do (i, j)
        Ui, Uj = inner(U[i], i), inner(U[j], j)
        return (hi(Ui, j) .- lo(Ui, j)) .* _d[j] .+ (hi(Uj, i) .- lo(Uj, i)) .* _d[i]
    end
    # elastic energy
    Ep = 0.5 * (sum(@. K * θ^2 + 2G * (-θ^2 / 3)) + sum(εk -> sum(2 .* G .* εk .^ 2), ε) +
          sum(((Gm, γm),) -> sum(Gm .* γm .^ 2), zip(m.Gv, γ)))
    dV = prod(g.d)
    return (; E = (Ek + Ep) * dV, Ek = Ek * dV, Ep = Ep * dV)
end

"""
    receiver_stencil(xg, x) -> (i, w)

Lower-corner indices `i` and weights `w` of the multilinear interpolation at the position `x` of
a field whose values live at the uniform coordinates `xg`, all tuples over the axes. Indices are
clamped so that `i .+ 1` stays in range; outside the outermost sample points this becomes linear
extrapolation.
"""
function receiver_stencil(xg, x)
    # grid coordinates of `x`, and the lower corner of the interpolation stencil
    s = (x .- first.(xg)) ./ step.(xg)
    i = clamp.(floor.(Int, s) .+ 1, 1, length.(xg) .- 1)
    return i, s .- (i .- 1)
end

"""
    multilinear_interp(A, (i, w))

Multilinear interpolation of `A` over the `2^N` corners of a stencil from
[`receiver_stencil`](@ref). An `Array` (on the CPU) is read in place; any other array, e.g. a
`CuArray` on the GPU, first has the `2 × … × 2` block of the stencil copied to the CPU, where
the interpolation is done.
In Distributed mode, the receiver may be owned by another process, in which case the stencil is
`nothing` and the result is zero.
"""
function multilinear_interp(A::Array{<:Any, N}, (i, w)::Tuple) where {N}
    corners = Iterators.product(ntuple(_ -> (0, 1), Val(N))...)
    return sum(corners) do δ
        prod(ntuple(k -> δ[k] == 0 ? 1 - w[k] : w[k], Val(N))) * A[(i .+ δ)...]
    end
end

function multilinear_interp(A::AbstractArray{<:Any, N}, (i, w)::Tuple) where {N}
    return multilinear_interp(Array(A[range.(i, i .+ 1)...]), (ntuple(_ -> 1, Val(N)), w))
end

multilinear_interp(A::AbstractArray, ::Nothing) = zero(eltype(A))
