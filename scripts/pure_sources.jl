include("backend.jl")
using ElasticWaveFD, CairoMakie, Printf

"""
    norm_history(s, m, p) -> (t, ‖∇⋅U‖, ‖∇×U‖)

Run the point pulse set up by `setup_point_pulse` and record the L2 norms of the divergence and
the curl after every step.
"""
function norm_history(s, m, p)
    ndiv() = norm_L2(divergence(s.Ux, s.Uy, p.dx, p.dy), p.dx, p.dy)
    nrot() = norm_L2(curl(s.Ux, s.Uy, p.dx, p.dy), p.dx, p.dy)
    t, d, r = [0.0], [ndiv()], [nrot()]
    run_point_pulse(s, m, p; nout = 1,
        callback = (it, ti) -> (push!(t, ti); push!(d, ndiv()); push!(r, nrot())))
    return t, d, r
end

cases = (
    (name = "pure P (Aψ = 0)", kw = (Aψ = 0.0,), unwanted = curl),
    (name = "pure S (Aφ = 0)", kw = (Aφ = 0.0,), unwanted = divergence))
nxs = [2^i for i in 6:10]
maxdiv = zeros(length(nxs), length(cases))
maxrot = zeros(length(nxs), length(cases))
histories = []   # (t, ‖∇⋅U‖, ‖∇×U‖) at nx = 256, for the plot

for (j, c) in enumerate(cases)
    println("\n", c.name, ": max over time of ‖∇⋅U‖ and ‖∇×U‖")
    @printf("%6s %12s %12s %8s %18s\n", "nx", "max‖∇⋅U‖", "max‖∇×U‖", "order",
        "max|Uy|/max|Ux|")
    for (i, nx) in enumerate(nxs)
        s, m, p = setup_point_pulse(backend, nx; c.kw...)
        t, nd, nr = norm_history(s, m, p)
        maxdiv[i, j] = maximum(nd)
        maxrot[i, j] = maximum(nr)
        nx == 256 && push!(histories, (t, nd, nr))
        unwanted_val = c.unwanted === curl ? maxrot[:, j] : maxdiv[:, j]
        ord = i == 1 ? "-" : @sprintf("%.2f", log2(unwanted_val[i - 1] / unwanted_val[i]))
        recstr = c.unwanted === curl ?
                 @sprintf("%.1e", maximum(abs, p.Uyr) / maximum(abs, p.Uxr)) : "-"
        @printf("%6d %12.3e %12.3e %8s %18s\n", nx, maxdiv[i, j], maxrot[i, j], ord, recstr)
    end
end
