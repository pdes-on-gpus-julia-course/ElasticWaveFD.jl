using ElasticWaveFD
using Test

# fallback if this test is called directly
@isdefined(BACKEND) || (const BACKEND = ElasticWaveFD.ThreadsBackend)

"""
    max_norms(nx; kw...) -> (max‖∇⋅U‖, max‖∇×U‖, p)

Run the point pulse on an `nx × nx` grid and return the maximum over time of the L2 norms of the
divergence and the curl, plus the host data `p` (for the receiver seismograms).
"""
function max_norms(nx; kw...)
    s, m, p = setup_point_pulse(nx; backend = BACKEND, kw...)
    ndiv() = norm_L2(divergence(s.Ux, s.Uy, p.dx, p.dy), p.dx, p.dy)
    ncur() = norm_L2(curl(s.Ux, s.Uy, p.dx, p.dy), p.dx, p.dy)
    md, mc = Ref(ndiv()), Ref(ncur())
    run_point_pulse(s, m, p; nout = 1,
        callback = (it, t) -> (md[] = max(md[], ndiv()); mc[] = max(mc[], ncur())))
    return md[], mc[], p
end

@testset "ElasticWaveFD.jl" begin
    @testset "Convergence" begin
        # the L2 errors at the receiver must decrease by a factor of 4 when the grid spacing is halved
        results = [run_point_pulse(nx; backend = BACKEND) for nx in (256, 512, 1024)]

        for (coarse, fine) in zip(results[1:(end - 1)], results[2:end])
            @test 3.5 < coarse.L2_errx / fine.L2_errx < 4.5
            @test 3.5 < coarse.L2_erry / fine.L2_erry < 4.5
        end
    end
    @testset "Pure P source (Aψ = 0)" begin
        # ∇×U stays zero to discretisation error (= small deviation compared to the divergence)
        conv_results = [max_norms(nx; Aψ = 0.0) for nx in (64, 128, 256)]
        results = [max_norms(nx; Aψ = 0.0) for nx in (256, 512)]
        # test curl against the div
        for (d, c, _) in results
            @test c < 2e-3 * d
        end
        # test convergence of the curl on a smaller grid
        for (coarse, fine) in zip(conv_results[1:(end - 1)], conv_results[2:end])
            @test 3.5 < coarse[2] / fine[2] < 4.5
        end

        # test the motion at the receiver
        p = last(results)[3]
        @test maximum(abs, p.Uyr) < 1e-12 * maximum(abs, p.Uxr)
    end
    @testset "Pure S source (Aφ = 0)" begin
        # ∇×U stays zero to discretisation error (= small deviation compared to the curl)
        conv_results = [max_norms(nx; Aφ = 0.0) for nx in (64, 128, 256)]
        results = [max_norms(nx; Aφ = 0.0) for nx in (256, 512)]
        # test div against the curl
        for (d, r, _) in results
            @test d < 2e-3 * r
        end
        # test convergence of the divergence on a smaller grid
        for (coarse, fine) in zip(conv_results[1:(end - 1)], conv_results[2:end])
            @test 3.5 < coarse[1] / fine[1] < 4.5
        end

        # test the motion at the receiver
        p = last(results)[3]
        @test maximum(abs, p.Uxr) < 1e-12 * maximum(abs, p.Uyr)
    end
    @testset "Energy conservation" begin
        # long run with many boundary reflections
        s, m, p = setup_point_pulse(128; backend = BACKEND, ttot = 50.0)
        _dx, _dy = 1.0 / p.dx, 1.0 / p.dy
        E0 = energy(s, m, _dx, _dy).E
        E = Float64[]
        run_point_pulse(s, m, p; nout = 1,
            callback = (it, t) -> push!(E, energy(s, m, _dx, _dy).E))
        # test for oscillations (<= 15% of the initial energy)
        @test maximum(abs, E .- E0) < 0.15 * E0
        n = length(E) ÷ 10
        # test for long-term conservation (no drift)
        @test abs(sum(E[(end - n + 1):end]) - sum(E[1:n])) / n < 1e-2 * E0
    end
end
