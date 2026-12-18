using ElasticWaveFD
using Test

# fallback if this test is called directly
@isdefined(backend) || include("backend.jl")

"""
    max_norms(nx; kw...) -> (max‖∇⋅U‖, max‖∇×U‖, p)

Run the point pulse set up by `setup_point_pulse(backend, nx; kw...)` and return the maximum
over time of the L2 norms of the divergence and the curl, plus the host data `p` (for the
receiver seismograms).
"""
function max_norms(nx; kw...)
    s, m, p = setup_point_pulse(backend, nx; kw...)
    ndiv() = norm_L2(divergence(s.U, p.grid.d), p.grid.d)
    ncur() = norm_L2(curl(s.U, p.grid.d), p.grid.d)
    md, mc = Ref(ndiv()), Ref(ncur())
    run_point_pulse(s, m, p; nout = 1,
        callback = (it, t) -> (md[] = max(md[], ndiv()); mc[] = max(mc[], ncur())))
    return md[], mc[], p
end

@testset "ElasticWaveFD.jl" begin
    @testset "Convergence" begin
        # the L2 errors at the receiver must decrease by a factor of 4 when the grid spacing is halved
        results = [run_point_pulse(backend, nx) for nx in (256, 512, 1024)]

        for (coarse, fine) in zip(results[1:(end - 1)], results[2:end])
            @test 3.5 < coarse.L2_err[1] / fine.L2_err[1] < 4.5
            @test 3.5 < coarse.L2_err[2] / fine.L2_err[2] < 4.5
        end
    end
    @testset "Convergence for several sources" begin
        # end time: 2 timesteps before the first boundary reflection reaches the receiver
        t_end(src, rec) = ElasticWaveFD.first_reflection_time(src, rec) - 2.0
        errors(nx, src, rec, ttot; pulse_kw...) = run_point_pulse(backend, nx;
            pulse = PointPulse(; xs = src, pulse_kw...), xr = rec, ttot)
        # 2nd order convergence is needed
        function test_convergence(src, rec, ttot)
            coarse, fine = errors(256, src, rec, ttot), errors(512, src, rec, ttot)
            @test 3.5 < coarse.L2_err[1] / fine.L2_err[1] < 4.5
            @test 3.5 < coarse.L2_err[2] / fine.L2_err[2] < 4.5
        end

        @testset "same receiver, sources from different directions" begin
            rec = (1.5, 0.0)
            offset = 1.8
            sources = (
                left = (rec[1] - offset, 0.0),
                below = (rec[1], -offset),
                diagonal = (rec[1] - offset / sqrt(2), -offset / sqrt(2)),
                generic = (rec[1] - offset * cosd(30), -offset * sind(30)))
            ttot = minimum(t_end(src, rec) for src in sources)
            for (name, src) in pairs(sources)
                @testset "$name" begin
                    test_convergence(src, rec, ttot)
                end
            end
            # mirror symmetry about y = 0, errors should agree to round-off
            below = errors(128, sources.below, rec, ttot)
            above = errors(128, (rec[1], offset), rec, ttot; Aψ = -0.15)
            @test below.L2_err[1] ≈ above.L2_err[1] rtol = 1e-8
            @test below.L2_err[2] ≈ above.L2_err[2] rtol = 1e-8
        end

        @testset "receiver per source" begin
            cases = (
                horizontal = ((-1.5, 0.0), (1.5, 0.0)),
                vertical = ((0.0, -1.5), (0.0, 1.5)),
                diagonal = ((-1.2, -1.2), (1.2, 1.2)),
                generic = ((-1.3, 0.7), (1.6, -0.4)))
            for (name, (src, rec)) in pairs(cases)
                @testset "$name" begin
                    test_convergence(src, rec, t_end(src, rec))
                end
            end
            # rotation by 90°: the error of Ux equals the error of Uy in the other
            ttot = t_end(cases.horizontal...)
            h = errors(128, cases.horizontal..., ttot)
            v = errors(128, cases.vertical..., ttot)
            @test h.L2_err[1] ≈ v.L2_err[2] rtol = 1e-8
            @test h.L2_err[2] ≈ v.L2_err[1] rtol = 1e-8
        end
    end
    @testset "Convergence in 3D" begin
        pulse = PointPulse(; xs = (-0.8, -0.3, 0.2), ε = 0.5, Aψ = (0.05, -0.1, 0.15))
        errors(n) = run_point_pulse(backend, n;
            l = (6.0, 6.0, 6.0), pulse, xr = (0.8, 0.3, -0.2), ttot = 3.6).L2_err
        coarse, fine = errors((64, 56, 48)), errors((128, 112, 96))
        @test all(3.5 .< coarse ./ fine .< 4.5)
    end
    @testset "Pure P source (Aψ = 0)" begin
        # ∇×U stays zero to discretisation error (= small deviation compared to the divergence)
        pulse = PointPulse(; Aψ = 0.0)
        conv_results = [max_norms(nx; pulse) for nx in (64, 128, 256)]
        results = [max_norms(nx; pulse) for nx in (256, 512)]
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
        @test maximum(abs, p.receiver.U[2]) < 1e-12 * maximum(abs, p.receiver.U[1])
    end
    @testset "Pure S source (Aφ = 0)" begin
        # ∇×U stays zero to discretisation error (= small deviation compared to the curl)
        pulse = PointPulse(; Aφ = 0.0)
        conv_results = [max_norms(nx; pulse) for nx in (64, 128, 256)]
        results = [max_norms(nx; pulse) for nx in (256, 512)]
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
        @test maximum(abs, p.receiver.U[1]) < 1e-12 * maximum(abs, p.receiver.U[2])
    end
    @testset "Energy conservation" begin
        # long run with many boundary reflections
        s, m, p = setup_point_pulse(backend, 128; ttot = 50.0)
        E0 = energy(s, m, p.grid).E
        E = Float64[]
        run_point_pulse(s, m, p; nout = 1,
            callback = (it, t) -> push!(E, energy(s, m, p.grid).E))
        # test for oscillations (<= 15% of the initial energy)
        @test maximum(abs, E .- E0) < 0.15 * E0
        n = length(E) ÷ 10
        # test for long-term conservation (no drift)
        @test abs(sum(E[(end - n + 1):end]) - sum(E[1:n])) / n < 1e-2 * E0
    end
    @testset "Boundaries" begin
        # initial energy and the energy after every step
        function energies(s, m, p)
            E0 = energy(s, m, p.grid).E
            E = Float64[]
            run_point_pulse(s, m, p; nout = 1,
                callback = (it, t) -> push!(E, energy(s, m, p.grid).E))
            return E0, E
        end
        @testset "free surface conserves the energy" begin
            # as for the free-slip walls above (the oscillation reaches 14.5 %)
            s, m, p = setup_point_pulse(
                backend, 128; ttot = 30.0, boundaries = Boundaries(; free_surface = true))
            E0, E = energies(s, m, p)
            @test maximum(abs, E .- E0) < 0.2 * E0
            n = length(E) ÷ 10
            @test abs(sum(E[(end - n + 1):end]) - sum(E[1:n])) / n < 1e-2 * E0
        end
        @testset "absorbing layers take the energy out" begin
            # without them the energy stays (test above); with them, the waves leave
            for free_surface in (false, true)
                s, m, p = setup_point_pulse(backend, 128; ttot = 30.0,
                    boundaries = Boundaries(; free_surface, absorbing = 16))
                E0, E = energies(s, m, p)
                @test last(E) < 1e-2 * E0
            end
        end
        @testset "free surface: Rayleigh wave speed" begin
            # a point pulse 0.4 below the free surface of a 16 × 8 domain with absorbing
            # layers on the other walls, and receivers on the surface
            nx, ny, lx, ly, ttot = 512, 256, 16.0, 8.0, 12.0
            vp, vs = 1.0, 1 / sqrt(3)
            g = Grid(backend, (nx, ny); l = (lx, ly))
            Δt, nt = ElasticWaveFD.stable_time_step_size(g, vp, ttot)
            pulse = PointPulse(; xs = (-5.0, ly / 2 - 0.4))
            s = State(g)
            ElasticWaveFD.set_initial!(s, g, ElasticWaveFD.initial_displacement(pulse))
            m = Material(g, ElasticWaveFD.Homogeneous(; vp, vs))
            b = ElasticWaveFD.boundary_parameters(
                Boundaries(; free_surface = true, absorbing = 40), g, vp)
            xr = [-3.0, -2.0, -1.0, 0.0, 1.0]
            receivers = [Receiver(g, (x, ly / 2), nt) for x in xr]
            simulate(s, m, g, receivers, Δt, nt;
                nout = nt, callback = (it, t) -> nothing, boundary = b)
            # the Rayleigh wave is the largest vertical motion on the surface after the S wave
            t = range(0, ttot; length = nt + 1)
            arrival = map(receivers) do r
                late = t .> hypot((r.x .- pulse.xs)...) / vs + 0.6
                t[argmax(abs.(r.U[2]) .* late)]
            end
            # speed from the slope of the arrival times (least squares)
            x̄, t̄ = sum(xr) / length(xr), sum(arrival) / length(arrival)
            slope = sum((xr .- x̄) .* (arrival .- t̄)) / sum((xr .- x̄) .^ 2)
            # Poisson solid: cR = vs √(2 - 2/√3) ≈ 0.9194 vs
            @test 1 / slope ≈ vs * sqrt(2 - 2 / sqrt(3)) rtol = 0.02
        end
        @testset "same absorption along x and y for Δx ≠ Δy" begin
            # 64 × 32 cells of the 8 × 8 domain: Δy = 2Δx, so the layers of 8 cells are twice
            # as thick along the bottom and top, and need half the damping rate for the same R
            g = Grid(backend, (64, 32))
            b = ElasticWaveFD.boundary_parameters(Boundaries(; absorbing = 8), g, 1.0)
            # amplitude left after the way through the layer and back: exp(-η0 L / 3vp)
            @test exp(-b.η0[1] * b.nb * g.d[1] / 3) ≈ 0.03
            @test exp(-b.η0[2] * b.nb * g.d[2] / 3) ≈ 0.03
            @test b.η0[1] ≈ 2 * b.η0[2]
        end
        @test_throws ArgumentError Boundaries(; absorbing = -1)
        @test_throws ArgumentError Boundaries(; R = 0.0)
        @test ElasticWaveFD.free_slip(Grid(backend, (16, 16, 16))).η0 == (0.0, 0.0, 0.0)
        @testset "3D: $name" for (name, boundaries) in (
            ("free slip", Boundaries()), ("free surface", Boundaries(; free_surface = true)),
            ("absorbing", Boundaries(; absorbing = 16)),
            ("free surface + absorbing", Boundaries(; free_surface = true, absorbing = 16)))
            # 64³ cells, a wider pulse than in 2D (4 cells); ~460 steps
            pulse = PointPulse(; xs = (-1.5, 0.0, 0.0), ε = 0.5, Aψ = (0.0, 0.1, 0.1))
            s, m, p = setup_point_pulse(
                backend, (64, 64, 64); pulse, xr = (1.5, 0.0, 0.0), ttot = 30.0, boundaries)
            E0, E = energies(s, m, p)
            if boundaries.absorbing == 0
                @test maximum(abs, E .- E0) < 0.2 * E0
                n = length(E) ÷ 10
                @test abs(sum(E[(end - n + 1):end]) - sum(E[1:n])) / n < 1e-2 * E0
            else
                @test last(E) < 1e-2 * E0
            end
        end
    end
end
