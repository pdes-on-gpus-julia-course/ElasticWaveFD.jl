using ElasticWaveFD
using Aqua
using Test

# to run only a subset of the tests, pass the names as arguments, e.g.
#   julia --project -e 'using Pkg; Pkg.test(test_args = ["reference"])'
selected(name) = isempty(ARGS) || any(a -> occursin(lowercase(a), lowercase(name)), ARGS)

@testset "ElasticWaveFD.jl" begin
    for file in ("aqua.jl", "integration.jl", "reference.jl")
        selected(file) && include(file)
    end
end
