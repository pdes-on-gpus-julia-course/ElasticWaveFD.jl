module ElasticWaveFD

using LinearAlgebra

export simulate, U_exact, setup_point_pulse, run_point_pulse, divergence, curl, norm_L2,
       energy

include("ThreadsBackend.jl")
include("analytic.jl")
include("simulate.jl")
include("point_pulse.jl")
include("math_helpers.jl")

end
