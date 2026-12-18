# Included into each backend module after its `@init_parallel_stencil` and
# `const BackendType`: adds the `State` and `Material` constructors for that backend,
# allocated with its `@zeros` and `@fill`, and `adapt` to its `Data.Array`.

ElasticWaveFD.Adapt.adapt_storage(::BackendType, A::AbstractArray) = convert(Data.Array, A)

function ElasticWaveFD.State(::BackendType, n::NTuple{N, Integer}) where {N}
    # zeros with one node more along each axis in dims
    staggered(dims...) = @zeros(ntuple(k -> ifelse(k in dims, n[k] + 1, n[k]), N)...)
    return State(
        ntuple(k -> staggered(k), N), # U
        ntuple(k -> staggered(k), N), # V
        ntuple(_ -> staggered(), N),  # σ
        map(dims -> staggered(dims...),
            ElasticWaveFD.shear_axes(Val(N)))) # τ
end

function ElasticWaveFD.Material(
        ::BackendType, n::NTuple{N, Integer}, medium::ElasticWaveFD.Homogeneous) where {N}
    return Material(@fill(medium.ρ, n...), @fill(medium.K, n...), @fill(medium.G, n...))
end
