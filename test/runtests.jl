# Runs all tests, or those whose file names contain one of the arguments, on the backend that the
# environment variable BACKEND selects (Threads, CUDA or AMDGPU; default Threads):
#   julia --project -e 'using Pkg; Pkg.test()'
#   julia --project -e 'using Pkg; Pkg.test(test_args = ["reference"])'
#   BACKEND=CUDA julia --project -e 'using Pkg; Pkg.test()'
using Test
import MPI

include("backend.jl")

any(startswith("--"), ARGS) &&
    error("select the backend with the environment variable BACKEND, e.g. BACKEND=CUDA")

function selected(name)
    isempty(ARGS) || any(a -> occursin(lowercase(a), lowercase(name)), ARGS)
end

@testset "ElasticWaveFD.jl ($backend_name)" begin
    for file in ("test_backend.jl", "aqua.jl", "analytic.jl", "integration.jl",
        "reference.jl")
        selected(file) && include(file)
    end
    # Distributed runs, one MPI job per process grid; the processes inherit BACKEND
    if selected("distributed.jl")
        # 2D on 2 × 1 and 2 × 2, 3D on 2 × 1 × 2 processes (exchanges along x and z)
        @testset "Distributed $(join(dims, "×"))" for dims in ((2, 1), (2, 2), (2, 1, 2))
            mpi = `$(MPI.mpiexec()) -n $(prod(dims)) $(Base.julia_cmd())
                   --project=$(Base.active_project()) -t 1
                   $(joinpath(@__DIR__, "distributed.jl")) $dims`
            @test success(pipeline(mpi; stdout, stderr))
        end
    end
end
