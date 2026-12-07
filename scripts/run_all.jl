# Runs every script in this folder in its own Julia process with this process's thread count and
# environment (BACKEND), continues past failures and exits nonzero if any script failed.
#   julia --project=scripts -t auto scripts/run_all.jl
using Printf

# wavefield_panel.jl is a helper the showcase scripts include
scripts = filter(
    f -> endswith(f, ".jl") && f ∉ ("backend.jl", "run_all.jl", "wavefield_panel.jl"),
    readdir(@__DIR__))
julia = `$(Base.julia_cmd()) --project=$(@__DIR__) -t $(Threads.nthreads())`

results = map(scripts) do f
    println("\n=== ", f)
    t = @elapsed proc = run(ignorestatus(`$julia $(joinpath(@__DIR__, f))`))
    return (; f, ok = success(proc), t)
end

println("\n=== summary")
for r in results
    @printf("%-34s %-6s %7.1f s\n", r.f, r.ok ? "ok" : "FAILED", r.t)
end
any(r -> !r.ok, results) && exit(1)
