# Included into one module per backend after its `@init_parallel_stencil`, with `ElasticWaveFD`,
# `State` and `Material` in scope and `const BackendType` set to its `Backend` type: adds
# `State(BackendType(), nx, ny)` and `Material(BackendType(), nx, ny, ρ0, vp, vs)`, allocated
# with that backend's `@zeros` and `@fill`.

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
        ::BackendType, nx::Integer, ny::Integer, ρ0::Real, vp::Real, vs::Real)
    return Material(@fill(ρ0, nx, ny), vp, vs)
end
