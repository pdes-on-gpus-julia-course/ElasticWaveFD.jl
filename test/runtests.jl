# Runs all tests, or those whose file names contain one of the arguments, on the backend that the
# environment variable BACKEND selects (Threads, CUDA or AMDGPU; default Threads):
#   julia --project -e 'using Pkg; Pkg.test()'
#   julia --project -e 'using Pkg; Pkg.test(test_args = ["reference"])'
#   BACKEND=CUDA julia --project -e 'using Pkg; Pkg.test()'
using Test

include("backend.jl")

any(startswith("--"), ARGS) &&
    error("select the backend with the environment variable BACKEND, e.g. BACKEND=CUDA")

function selected(name)
    isempty(ARGS) || any(a -> occursin(lowercase(a), lowercase(name)), ARGS)
end

@testset "ElasticWaveFD.jl ($backend_name)" begin
    for file in ("test_backend.jl", "aqua.jl", "integration.jl", "reference.jl")
        selected(file) && include(file)
    end
end
