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
    sc, mc, pc = setup_point_pulse(64)
    sb, mb, pb = setup_point_pulse(64; backend = BACKEND)
    @test sb.Ux isa BACKEND.Data.Array && mb.K isa BACKEND.Data.Array
    ElasticWaveFD.step!(sc, mc, pc.dx, pc.dy, pc.Δt, pc.Δt / 2)
    ElasticWaveFD.step!(sb, mb, pb.dx, pb.dy, pb.Δt, pb.Δt / 2)
    @test Array(sb.Ux) ≈ sc.Ux
    @test Array(sb.Uy) ≈ sc.Uy
end
