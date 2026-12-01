using Pkg
using Test
using ElasticWaveFD

const flags = Dict(
    "backend" => (default = "Threads", allowed = ("Threads", "CUDA", "AMDGPU")),
)

function parse_flags(args)
    options = Dict(name => spec.default for (name, spec) in flags)
    for arg in args
        m = match(r"^--([^=]+)=(.*)$", arg)
        isnothing(m) && error("invalid flag $arg; expected --name=value")
        name, value = m.captures
        haskey(flags, name) ||
            error("unknown flag --$name; supported flags are: $(join(keys(flags), ", "))")
        value in flags[name].allowed ||
            error("invalid --$name=$value; expected one of $(join(flags[name].allowed, ", "))")
        options[name] = value
    end
    return options
end

const options = parse_flags(filter(startswith("--"), ARGS))
const selection = filter(!startswith("--"), ARGS)

# to run only a subset of the tests, pass the names as arguments, e.g.
#   julia --project -e 'using Pkg; Pkg.test(test_args = ["reference"])'
# the tests can be run with a specific backend using the --backend flag, e.g.
#   julia --project -e 'using Pkg; Pkg.test(test_args = ["--backend=CUDA"])'

const backend_name = options["backend"]

function selected(name)
    isempty(selection) || any(a -> occursin(lowercase(a), lowercase(name)), selection)
end

# Load the backend dependencies if necessary
if backend_name == "CUDA"
    Pkg.add("CUDA")
    import CUDA
    const backend = CUDAGPU()
elseif backend_name == "AMDGPU"
    Pkg.add("AMDGPU")
    import AMDGPU
    const backend = ROCmGPU()
else
    const backend = ThreadsCPU()
end

@testset "ElasticWaveFD.jl ($backend_name)" begin
    for file in ("test_backend.jl", "aqua.jl", "integration.jl", "reference.jl")
        selected(file) && include(file)
    end
end
