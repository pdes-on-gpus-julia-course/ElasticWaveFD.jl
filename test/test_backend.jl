using ElasticWaveFD
using Test

# fallback if this test is called directly
@isdefined(backend) || include("backend.jl")

@testset "adapt to the backend arrays" begin
    # integers, so that a missing conversion to Float64 changes the type
    A = adapt(backend, [1 2; 3 4])
    if backend_name == "Threads"
        @test A isa Array{Float64, 2}
    elseif backend_name == "CUDA"
        @test A isa CUDA.CuArray{Float64, 2}
    elseif backend_name == "AMDGPU"
        @test A isa AMDGPU.ROCArray{Float64, 2}
    else
        error("no array type test for backend $backend_name")
    end
    @test Array(A) == [1 2; 3 4]
end

# all sizes differ, so that a swapped axis changes a size
state_sizes = (
    ((5, 3), ((6, 3), (5, 4)), ((6, 4),)),
    ((5, 3, 4), ((6, 3, 4), (5, 4, 4), (5, 3, 5)), ((6, 4, 4), (6, 3, 5), (5, 4, 5))))
@testset "State on the backend in $(length(n))D" for (n, faces, edges) in state_sizes
    s = State(Grid(backend, n))
    @test size.(s.U) == size.(s.V) == faces
    @test all(==(n), size.(s.σ))
    @test size.(s.τ) == edges
    @test all(iszero, (s.U..., s.V..., s.σ..., s.τ...))
end

@testset "initial displacement on the backend" begin
    U0 = (x, y) -> (x + 2y, x * y^2)
    # nx ≠ ny, so that swapped coordinates change a size
    g = Grid(backend, (5, 3))
    s = ElasticWaveFD.set_initial!(State(g), g, U0)
    @test Array(s.U[1]) ≈ [U0(x, y)[1] for x in g.v[1], y in g.c[2]]
    @test Array(s.U[2]) ≈ [U0(x, y)[2] for x in g.c[1], y in g.v[2]]
end

@testset "receiver on the backend in $(N)D" for N in (2, 3)
    # multilinear in each component, so the receiver interpolates exactly what set_initial!
    # wrote; sizes and extents differ, so that swapped axes or coordinates change the values
    U0 = (x...) -> ntuple(k -> k + sum(ntuple(j -> j * x[j], length(x))) + k * prod(x), length(x))
    n = (5, 3, 4)[1:N]
    g = Grid(backend, n; l = (8.0, 6.0, 7.0)[1:N])
    s = ElasticWaveFD.set_initial!(State(g), g, U0)
    xr = (0.7, -1.1, 0.4)[1:N]
    r = ElasticWaveFD.record!(Receiver(g, xr, 0), s, 0)
    @test all(only.(r.U) .≈ U0(xr...))
end

@testset "Material from a medium function in $(N)D" for N in (2, 3)
    medium(x...) = (ρ = 1 + x[1]^2, K = 2 + x[2]^2, G = 1 + prod(abs2, x))
    g = Grid(backend, (5, 3, 4)[1:N])
    m = adapt(Array, Material(g, medium))
    at(f) = [getfield(medium(x...), f) for x in Iterators.product(g.c...)]
    @test m.K ≈ at(:K)
    @test m.G ≈ at(:G)
    ρ = at(:ρ)
    @test m._ρ[1] ≈
          2 ./
          (ρ[1:(end - 1), ntuple(_ -> :, N - 1)...] .+ ρ[2:end, ntuple(_ -> :, N - 1)...])
end

@testset "adapt State and Material to the backend" begin
    # check conversion also on CPU as there Float32 should be converted to Float64
    s_cpu, m_cpu, _ = setup_point_pulse(ThreadsCPU(), (5, 3))
    f32(A) = Float32.(A)
    s32 = State(map.(f32, (s_cpu.U, s_cpu.V, s_cpu.σ, s_cpu.τ))...)
    m32 = Material(f32(m_cpu.K), f32(m_cpu.G), map(f32, m_cpu._ρ), map(f32, m_cpu.Gv))
    s, m, _ = setup_point_pulse(backend, (5, 3))
    @test adapt(backend, s32) isa typeof(s) && adapt(backend, m32) isa typeof(m)
    @test all(Array.(adapt(backend, s32).U) .== s32.U)
    @test all(Array.(adapt(backend, m32).Gv) .== m32.Gv)
end

pulse3D = PointPulse(; xs = (0.0, 0.0, 0.0), Aψ = (0.0, 0.1, 0.1))
@testset "step! on the backend matches the CPU in $(length(n))D" for (n, kw) in (
    ((64, 64), (;)), ((24, 20, 16), (; pulse = pulse3D, xr = (1.5, 0.0, 0.0))))
    s_cpu, m_cpu, p_cpu = setup_point_pulse(ThreadsCPU(), n; kw...)
    s, m, p = setup_point_pulse(backend, n; kw...)
    ElasticWaveFD.step!(s_cpu, m_cpu, p_cpu.grid, p_cpu.Δt, p_cpu.Δt / 2)
    ElasticWaveFD.step!(s, m, p.grid, p.Δt, p.Δt / 2)
    @test all(k -> Array(s.U[k]) ≈ s_cpu.U[k], eachindex(n))
end
