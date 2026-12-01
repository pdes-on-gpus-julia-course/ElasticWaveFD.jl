using ElasticWaveFD
using Test

# fallback if this test is called directly
@isdefined(BACKEND) || (const BACKEND = ElasticWaveFD.ThreadsBackend)

# Reference test: compare a run on a 256 × 256 grid with values from the original template version
@testset "Reference solution (nx = 256)" begin
    # max|Ux|, max|Uy| over the whole domain every 10 steps and after the last step (it = 349)
    # output from the original version with 3 decimals
    ref = Dict(
        10 => (2.843, 2.843), 20 => (2.400, 2.400), 30 => (2.303, 2.303),
        40 => (2.149, 2.149), 50 => (1.969, 1.969), 60 => (1.809, 1.809),
        70 => (1.670, 1.670), 80 => (1.567, 1.567), 90 => (1.485, 1.485),
        100 => (1.406, 1.406), 110 => (1.336, 1.337), 120 => (1.371, 1.287),
        130 => (1.252, 1.237), 140 => (1.186, 1.187), 150 => (1.153, 1.159),
        160 => (1.119, 1.118), 170 => (1.228, 1.162), 180 => (1.363, 1.124),
        190 => (1.420, 1.152), 200 => (1.445, 1.168), 210 => (1.466, 1.192),
        220 => (1.464, 1.694), 230 => (1.457, 1.807), 240 => (1.445, 1.695),
        250 => (1.462, 1.591), 260 => (1.358, 1.497), 270 => (1.378, 1.420),
        280 => (1.359, 1.370), 290 => (1.321, 1.425), 300 => (1.279, 1.675),
        310 => (1.327, 2.220), 320 => (1.525, 1.208), 330 => (1.476, 1.172),
        340 => (1.062, 1.229), 349 => (1.710, 1.252))

    # because the reference values have only 3 decimals
    tol = 6e-4

    s, m, p = setup_point_pulse(256; backend = BACKEND)
    @test p.nt == 349
    got = Dict{Int, Tuple{Float64, Float64}}()
    err = run_point_pulse(s, m, p; nout = 10,
        callback = (it, t) -> (got[it] = (maximum(abs, s.Ux), maximum(abs, s.Uy))))

    @test sort(collect(keys(got))) == sort(collect(keys(ref)))
    for it in sort(collect(keys(ref)))
        @test got[it][1] ≈ ref[it][1] atol = tol
        @test got[it][2] ≈ ref[it][2] atol = tol
    end
end
