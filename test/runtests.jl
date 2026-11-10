using ElasticWaveFD
using Aqua
using Test

@testset "ElasticWaveFD.jl" begin
    @testset "Aqua" begin
        Aqua.test_all(ElasticWaveFD)
    end
end
