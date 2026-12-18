module ElasticWaveFD

using Adapt: Adapt, adapt
using LinearAlgebra: norm

export State, Material, Homogeneous, PointPulse, Receiver, Boundaries, boundary_parameters,
       simulate, step!, U_exact, setup_point_pulse, run_point_pulse, initial_displacement,
       set_initial!, stable_time_step_size, divergence, curl, norm_L2, energy, ThreadsCPU,
       CUDAGPU, ROCmGPU, Distributed, Grid, adapt

include("backends.jl")
include("media.jl")
include("initial_conditions.jl")
include("distributed.jl")
include("grid.jl")
include("fields.jl")
include("math_helpers.jl")
include("boundaries.jl")
include("receivers.jl")
include("analytic.jl")
include("simulate.jl")
include("ThreadsBackend.jl")
include("point_pulse.jl")

end
