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
    s = State(backend, n)
    @test size.(s.U) == size.(s.V) == faces
    @test all(==(n), size.(s.σ))
    @test size.(s.τ) == edges
    @test all(iszero, (s.U..., s.V..., s.σ..., s.τ...))
end

@testset "initial displacement on the backend" begin
    U0 = (x, y) -> (x + 2y, x * y^2)
    # nx ≠ ny, so that swapped coordinates change a size
    g = Grid(backend, (5, 3))
    s = ElasticWaveFD.set_initial!(State(backend, (5, 3)), g, U0)
    @test Array(s.U[1]) ≈ [U0(x, y)[1] for x in g.v[1], y in g.c[2]]
    @test Array(s.U[2]) ≈ [U0(x, y)[2] for x in g.c[1], y in g.v[2]]
end

@testset "step! on the backend matches the CPU" begin
    # the backend module that `backend` dispatches to
    mod = backend_name == "Threads" ? ElasticWaveFD.ThreadsBackend :
          Base.get_extension(ElasticWaveFD, Symbol(:ElasticWaveFD, backend_name, :Ext))

    N = 64
    s_cpu, m_cpu, p_cpu = setup_point_pulse(ThreadsCPU(), N)
    s, m, p = setup_point_pulse(backend, N)
    @test s.U[1] isa mod.Data.Array && m.K isa mod.Data.Array
    ElasticWaveFD.step!(
        ThreadsCPU(), s_cpu, m_cpu, p_cpu.grid.d..., p_cpu.Δt, p_cpu.Δt / 2)
    ElasticWaveFD.step!(backend, s, m, p.grid.d..., p.Δt, p.Δt / 2)
    @test Array(s.U[1]) ≈ s_cpu.U[1]
    @test Array(s.U[2]) ≈ s_cpu.U[2]
end
