module ElasticWaveFDImplicitGlobalGridExt

using ImplicitGlobalGrid, MPI
using ElasticWaveFD: ElasticWaveFD, Distributed

function ElasticWaveFD.active_processes()
    return ImplicitGlobalGrid.grid_is_initialized() ? get_global_grid().nprocs : 0
end

function ElasticWaveFD.partition(::Distributed, n::NTuple{N, Int}) where {N}
    N <= 3 || throw(ArgumentError("ImplicitGlobalGrid has at most 3 axes; got $N"))
    gg = get_global_grid()
    # the axes beyond N have one cell
    (n..., ntuple(_ -> 1, 3 - N)...) == Tuple(gg.nxyz) ||
        throw(ArgumentError("$(join(n, " × ")) cells, but the global grid has \
                             $(join(gg.nxyz, " × ")) per process"))
    offset = ntuple(d -> gg.coords[d] * (gg.nxyz[d] - gg.overlaps[d]), N)
    owned = ntuple(N) do d
        nd, ol, hw = gg.nxyz[d], gg.overlaps[d], gg.halowidths[d]
        lo = gg.coords[d] == 0 ? 1 : 1 + hw
        hi = gg.coords[d] == gg.dims[d] - 1 ? nd : nd - ol + hw
        lo:hi
    end
    return (; offset, nglobal = ntuple(d -> (nx_g, ny_g, nz_g)[d](), N), owned)
end

ElasticWaveFD.exchange_halo!(::Distributed, A...) = update_halo!(A...)

function ElasticWaveFD.combine_traces!(::Distributed, traces...)
    comm = get_global_grid().comm
    foreach(tr -> MPI.Allreduce!(tr, +, comm), traces)
    return
end

end
