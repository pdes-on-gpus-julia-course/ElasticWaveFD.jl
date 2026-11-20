module ElasticWaveFD

using LinearAlgebra

export simulate, U_exact, setup_point_pulse, run_point_pulse

include("analytic.jl")
include("simulate.jl")
include("point_pulse.jl")

end
