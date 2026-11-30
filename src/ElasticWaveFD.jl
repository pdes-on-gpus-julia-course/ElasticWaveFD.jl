module ElasticWaveFD

using LinearAlgebra

export simulate, U_exact, setup_point_pulse, run_point_pulse, divergence, curl, norm_L2,
       energy

include("math_helpers.jl")
include("analytic.jl")
include("simulate.jl")
include("ThreadsBackend.jl")
include("point_pulse.jl")

end
