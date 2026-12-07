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

@testset "State on the backend" begin
    # nx ≠ ny, so that a swapped dimension changes a size
    s = State(backend, 5, 3)
    @test size.((s.Ux, s.Uy, s.Vx, s.Vy, s.σxx, s.σyy, s.τxy)) ==
          ((6, 3), (5, 4), (6, 3), (5, 4), (5, 3), (5, 3), (6, 4))
    @test all(iszero, (s.Ux, s.Uy, s.Vx, s.Vy, s.σxx, s.σyy, s.τxy))
end

@testset "initial displacement on the backend" begin
    U0 = (x, y) -> (x + 2y, x * y^2)
    # nx ≠ ny, so that swapped coordinates change a size
    g = Grid(backend, 5, 3)
    s = ElasticWaveFD.set_initial!(State(backend, 5, 3), g, U0)
    @test Array(s.Ux) ≈ [U0(x, y)[1] for x in g.xv, y in g.yc]
    @test Array(s.Uy) ≈ [U0(x, y)[2] for x in g.xc, y in g.yv]
end

@testset "material from a medium on the backend" begin
    medium = (x, y) -> (ρ = 1 + x^2, K = 2 + y^2, G = 1 + x^2 * y^2)
    # nx ≠ ny, so that swapped coordinates change a size
    g = Grid(backend, 5, 3)
    m = Material(g, medium)
    @test Array(m.K) ≈ [medium(x, y).K for x in g.xc, y in g.yc]
    @test Array(m.G) ≈ [medium(x, y).G for x in g.xc, y in g.yc]
    ρ = [medium(x, y).ρ for x in g.xc, y in g.yc]
    @test Array(m._ρx) ≈ 2 ./ (ρ[1:(end - 1), :] + ρ[2:end, :])
end

@testset "step! on the backend matches the CPU" begin
    # the backend module that `backend` dispatches to
    mod = backend_name == "Threads" ? ElasticWaveFD.ThreadsBackend :
          Base.get_extension(ElasticWaveFD, Symbol(:ElasticWaveFD, backend_name, :Ext))

    N = 64
    s_cpu, m_cpu, p_cpu = setup_point_pulse(ThreadsCPU(), N)
    s, m, p = setup_point_pulse(backend, N)
    @test s.Ux isa mod.Data.Array && m.K isa mod.Data.Array
    ElasticWaveFD.step!(
        ThreadsCPU(), s_cpu, m_cpu, p_cpu.grid.dx, p_cpu.grid.dy, p_cpu.Δt, p_cpu.Δt / 2)
    ElasticWaveFD.step!(backend, s, m, p.grid.dx, p.grid.dy, p.Δt, p.Δt / 2)
    @test Array(s.Ux) ≈ s_cpu.Ux
    @test Array(s.Uy) ≈ s_cpu.Uy
end
