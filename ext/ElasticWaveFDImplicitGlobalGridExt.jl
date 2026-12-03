module ElasticWaveFDImplicitGlobalGridExt

using ImplicitGlobalGrid, MPI
using ElasticWaveFD: ElasticWaveFD, Distributed

function ElasticWaveFD.active_processes()
    return ImplicitGlobalGrid.grid_is_initialized() ? get_global_grid().nprocs : 0
end

function ElasticWaveFD.partition(::Distributed, nx, ny)
    gg = get_global_grid()
    (nx, ny) == Tuple(gg.nxyz[1:2]) ||
        throw(ArgumentError("$nx × $ny cells, but the global grid has $(gg.nxyz[1]) × $(gg.nxyz[2]) per process"))
    offset = ntuple(d -> gg.coords[d] * (gg.nxyz[d] - gg.overlaps[d]), 2)
    owned = ntuple(2) do d
        n, ol, hw = gg.nxyz[d], gg.overlaps[d], gg.halowidths[d]
        lo = gg.coords[d] == 0 ? 1 : 1 + hw
        hi = gg.coords[d] == gg.dims[d] - 1 ? n : n - ol + hw
        lo:hi
    end
    return (; offset, nglobal = (nx_g(), ny_g()), owned)
end

ElasticWaveFD.exchange_halo!(::Distributed, A...) = update_halo!(A...)

function ElasticWaveFD.combine_traces!(::Distributed, traces...)
    comm = get_global_grid().comm
    foreach(tr -> MPI.Allreduce!(tr, +, comm), traces)
    return
end

end
