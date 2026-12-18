# Builds the documentation:
#   julia --project=docs -e 'using Pkg; Pkg.instantiate()'   # once
#   julia --project=docs docs/make.jl                          # then open docs/build/index.html
using Documenter
using ElasticWaveFD

DocMeta.setdocmeta!(ElasticWaveFD, :DocTestSetup, :(using ElasticWaveFD); recursive = true)

makedocs(;
    modules = [ElasticWaveFD],
    sitename = "ElasticWaveFD.jl",
    # ParallelStencil adds a documented module `Data` to each backend module
    # (ElasticWaveFD.ThreadsBackend.Data), which is not ours to document
    checkdocs_ignored_modules = [ElasticWaveFD.ThreadsBackend],
    authors = "Philipp Obrist, Daniel Stalder",
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",   # nice URLs online, plain files locally
        edit_link = "main"
    ),
    pages = [
        "Home" => "index.md",
        "Manual" => "manual.md",
        "Examples" => "examples.md",
        "Performance and scaling" => "performance.md",
        "Running on Daint (CSCS)" => "daint.md",
        "References" => "references.md",
        "API reference" => "reference.md"
    ]
)

# only for GitHub Actions
deploydocs(;
    repo = "github.com/pdes-on-gpus-julia-course/ElasticWaveFD.jl",
    devbranch = "main"
)
