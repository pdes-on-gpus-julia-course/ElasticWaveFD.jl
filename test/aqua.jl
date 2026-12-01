using ElasticWaveFD
using Aqua
using Test

@testset "Aqua" begin
    Aqua.test_all(ElasticWaveFD)
end
