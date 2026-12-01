using ElasticWaveFD
using Test

# fallback if this test is called directly
@isdefined(backend) || (const backend = "Threads")
@isdefined(BACKEND) || (const BACKEND = ElasticWaveFD.ThreadsBackend)

@testset "backend Data.Array" begin
    if backend == "Threads"
        @test ElasticWaveFD.ThreadsBackend.Data.Array{2} <: Array{Float64, 2}
    elseif backend == "CUDA"
        ext = Base.get_extension(ElasticWaveFD, :ElasticWaveFDCUDAExt)
        @test ext.Data.Array{2} <: CUDA.CuArray{Float64, 2}
    elseif backend == "AMDGPU"
        ext = Base.get_extension(ElasticWaveFD, :ElasticWaveFDAMDGPUExt)
        @test ext.Data.Array{2} <: AMDGPU.ROCArray{Float64, 2}
    else
        error("no Data.Array test for backend $backend")
    end
end
@testset "step! on the backend" begin
    # reference value on the CPU
    pc = setup_point_pulse(64)
    pb = setup_point_pulse(64; backend = BACKEND)
    @test pb.Ux isa BACKEND.Data.Array
    ElasticWaveFD.step!(pc.Ux, pc.Uy, pc.Vx, pc.Vy, pc.θ, pc.σxx,
        pc.σyy, pc.τxy, pc.K, pc.G, pc.ρx, pc.ρy, pc.Gv,
        pc.dx, pc.dy, pc.Δt, pc.Δt / 2)
    ElasticWaveFD.step!(pb.Ux, pb.Uy, pb.Vx, pb.Vy, pb.θ, pb.σxx,
        pb.σyy, pb.τxy, pb.K, pb.G, pb.ρx, pb.ρy, pb.Gv,
        pb.dx, pb.dy, pb.Δt, pb.Δt / 2)
    @test Array(pb.Ux) ≈ pc.Ux
    @test Array(pb.Uy) ≈ pc.Uy
end
