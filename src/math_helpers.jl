# `A` without its last (lo) or first (hi) entry along axis `k`.
lo(A, k) = selectdim(A, k, 1:(size(A, k) - 1))
hi(A, k) = selectdim(A, k, 2:size(A, k))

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
    energy(s::State{2}, m::Material{2}, g::Grid{2}) -> (; E, Ek, Ep)

Total energy `E = ∫ ½ρ|V|² + ½ σ:ε dA` of the state `s` in the medium `m` on the grid `g`.

- `Ek`: kinetic energy `½ρ(Vx² + Vy²)`, with `Vx`, `Vy` on the interior faces and the faces
  of a free surface (half a cell).
- `Ep`: elastic energy `½ σ:ε` of the current displacement `U`. With Hooke's law this is
  `½[Kθ² + 2G(εxx² + εyy² - θ²/3)]` in the cell centres plus `½ G γ²` in the interior vertices,
  where `θ = ∇⋅U` and `γ = ∂Ux/∂y + ∂Uy/∂x = 2εxy`.
- `E = Ek + Ep`.
"""
@views function energy(s::State{2}, m::Material{2}, g::Grid{2})
    _dx, _dy = 1 ./ g.d
    (Ux, Uy), (Vx, Vy) = s.U, s.V
    (; K, G) = m
    (_ρx, _ρy), (Gv,) = m._ρ, m.Gv
    # kinetic energy
    Ek = 0.5 * (sum(Vx[2:(end - 1), :] .^ 2 ./ _ρx) + sum(Vy[:, 2:(end - 1)] .^ 2 ./ _ρy))
    # free surface: faces hold half a cell (zero for a free-slip wall)
    Ek += 0.25 * sum(Vy[:, end] .^ 2 ./ _ρy[:, end])
    # strains of the current displacement
    εxx = (Ux[2:end, :] .- Ux[1:(end - 1), :]) .* _dx
    εyy = (Uy[:, 2:end] .- Uy[:, 1:(end - 1)]) .* _dy
    θ = εxx .+ εyy
    γ = (Ux[2:(end - 1), 2:end] .- Ux[2:(end - 1), 1:(end - 1)]) .* _dy .+
        (Uy[2:end, 2:(end - 1)] .- Uy[1:(end - 1), 2:(end - 1)]) .* _dx
    # elastic energy
    Ep = 0.5 * (sum(@. K * θ^2 + 2G * (εxx^2 + εyy^2 - θ^2 / 3)) + sum(@. Gv * γ^2))
    dA = prod(g.d)
    return (; E = (Ek + Ep) * dA, Ek = Ek * dA, Ep = Ep * dA)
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
