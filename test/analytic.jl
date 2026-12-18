module AnalyticTests

using ElasticWaveFD
using ElasticWaveFD: initial_displacement, cross
using Test

# Check the exact solution: initial displacement, start at rest and solve the equation.

const h = 1e-3
const vp, vs = 1.0, 1 / sqrt(3)
norm2(v) = sqrt(sum(abs2, v))

# exact displacement as a vector
U(pulse, x, t) = collect(U_exact(pulse, vp, vs, Tuple(x), t))
shift(N, k) = [i == k ? h : 0.0 for i in 1:N]

function jacobian(pulse, x, t)
    N = length(x)
    J = zeros(N, N)
    for j in 1:N
        e = shift(N, j)
        J[:, j] = (U(pulse, x .+ e, t) .- U(pulse, x .- e, t)) ./ (2h)
    end
    return J
end

divergence_fd(pulse, x, t) = sum(i -> jacobian(pulse, x, t)[i, i], 1:length(x))

function curl_fd(pulse, x, t)
    J = jacobian(pulse, x, t)
    return length(x) == 2 ? [J[2, 1] - J[1, 2]] :
           [J[3, 2] - J[2, 3], J[1, 3] - J[3, 1], J[2, 1] - J[1, 2]]
end

# residual of the elastic wave equation according to the reference paper
function wave_equation_residual(pulse, x, t)
    N = length(x)
    Utt = (U(pulse, x, t + h) .- 2 .* U(pulse, x, t) .+ U(pulse, x, t - h)) ./ h^2
    graddiv = [(divergence_fd(pulse, x .+ shift(N, k), t) -
                divergence_fd(pulse, x .- shift(N, k), t)) / (2h) for k in 1:N]
    lap = sum(
        k -> (U(pulse, x .+ shift(N, k), t) .- 2 .* U(pulse, x, t) .+
              U(pulse, x .- shift(N, k), t)) ./ h^2,
        1:N)
    return norm2(Utt .- ((vp^2 - vs^2) .* graddiv .+ vs^2 .* lap)) / norm2(Utt)
end

cases = (
    (name = "2D", x = [-0.9, 0.5], pulse = kw -> PointPulse(; kw...),
        axis = 0.15),
    (name = "3D", x = [0.7, -0.4, 0.5],
        pulse = kw -> PointPulse(; xs = (0.0, 0.0, 0.0), kw...),
        axis = (0.05, -0.1, 0.15)))

@testset "Exact solution" begin
    @testset "$(c.name)" for c in cases
        pulse = c.pulse((; Aψ = c.axis))
        @testset "matches the initial displacement" begin
            @test U(pulse, c.x, 0.0) ≈ collect(initial_displacement(pulse)(c.x...))
        end
        @testset "starts at rest" begin
            # U is even in t, so the central difference is zero up to round-off
            @test norm2((U(pulse, c.x, h) .- U(pulse, c.x, -h)) ./ (2h)) <
                  1e-10 * norm2(U(pulse, c.x, 0.0))
        end
        @testset "solves the elastic wave equation at t = $t" for t in (0.5, 0.9, 1.4)
            @test wave_equation_residual(pulse, c.x, t) < 1e-3
        end
    end

    @testset "S axis matches the dimension" begin
        @test_throws ArgumentError PointPulse(; xs = (0.0, 0.0, 0.0), Aψ = 0.15)
        @test_throws ArgumentError PointPulse(; xs = (0.0, 0.0), Aψ = (0.0, 0.0, 0.1))
    end
end

end
