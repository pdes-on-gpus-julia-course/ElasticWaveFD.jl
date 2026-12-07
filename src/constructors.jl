# Included into each backend module after its `@init_parallel_stencil` and
# `const BackendType`: adds the `State` and `Material` constructors for that backend,
# allocated with its `@zeros` and `@fill`.

function ElasticWaveFD.State(::BackendType, nx::Integer, ny::Integer)
    return State(
        @zeros(nx + 1, ny), # x-faces
        @zeros(nx, ny + 1), # y-faces
        @zeros(nx + 1, ny), # x-faces
        @zeros(nx, ny + 1), # y-faces
        @zeros(nx, ny), # centres
        @zeros(nx, ny), # centres
        @zeros(nx, ny), # centres
        @zeros(nx + 1, ny + 1) # vertices
    )
end

function ElasticWaveFD.Material(
        ::BackendType, nx::Integer, ny::Integer, medium::ElasticWaveFD.Homogeneous)
    return Material(@fill(medium.ρ, nx, ny),
        @fill(medium.K, nx, ny),
        @fill(medium.G, nx, ny))
end
