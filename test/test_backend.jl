using ElasticWaveFD
using Test

# fallback if this test is called directly
@isdefined(backend) || include("backend.jl")

@testset "backend Data.Array" begin
    if backend_name == "Threads"
        @test ElasticWaveFD.ThreadsBackend.Data.Array{2} <: Array{Float64, 2}
    elseif backend_name == "CUDA"
        ext = Base.get_extension(ElasticWaveFD, :ElasticWaveFDCUDAExt)
        @test ext.Data.Array{2} <: CUDA.CuArray{Float64, 2}
    elseif backend_name == "AMDGPU"
        ext = Base.get_extension(ElasticWaveFD, :ElasticWaveFDAMDGPUExt)
        @test ext.Data.Array{2} <: AMDGPU.ROCArray{Float64, 2}
    else
        error("no Data.Array test for backend $backend_name")
    end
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

pulse3D = PointPulse(; xs = (0.0, 0.0, 0.0), Aψ = (0.0, 0.1, 0.1))
@testset "step! on the backend matches the CPU in $(length(n))D" for (n, kw) in (
    ((64, 64), (;)), ((24, 20, 16), (; pulse = pulse3D, xr = (1.5, 0.0, 0.0))))
    # the backend module that `backend` dispatches to
    mod = backend_name == "Threads" ? ElasticWaveFD.ThreadsBackend :
          Base.get_extension(ElasticWaveFD, Symbol(:ElasticWaveFD, backend_name, :Ext))

    s_cpu, m_cpu, p_cpu = setup_point_pulse(ThreadsCPU(), n; kw...)
    s, m, p = setup_point_pulse(backend, n; kw...)
    @test s.U[1] isa mod.Data.Array && m.K isa mod.Data.Array
    ElasticWaveFD.step!(s_cpu, m_cpu, p_cpu.grid, p_cpu.Δt, p_cpu.Δt / 2)
    ElasticWaveFD.step!(s, m, p.grid, p.Δt, p.Δt / 2)
    @test all(k -> Array(s.U[k]) ≈ s_cpu.U[k], eachindex(n))
end
