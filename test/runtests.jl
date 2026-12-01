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

const backend_option = options["backend"]

function selected(name)
    isempty(selection) || any(a -> occursin(lowercase(a), lowercase(name)), selection)
end

# Load the backend dependencies if necessary
if backend_option == "CUDA"
    Pkg.add("CUDA")
    import CUDA
elseif backend_option == "AMDGPU"
    Pkg.add("AMDGPU")
    import AMDGPU
end

const backend = backend_option == "Threads" ? ElasticWaveFD.ThreadsBackend :
                Base.get_extension(ElasticWaveFD, Symbol("ElasticWaveFD", backend_option, "Ext"))

isnothing(backend) && error("the $backend_option extension of ElasticWaveFD did not load")

@testset "ElasticWaveFD.jl ($backend_option)" begin
    for file in ("test_backend.jl", "aqua.jl", "integration.jl", "reference.jl")
        selected(file) && include(file)
    end
end
