// MPI halo exchange on meshes written by Python's save_decomposition().
//   mpiexec -n 4 halo_mpi case          (reads case.rank<r>.npz)
// Each rank fills phi(x) on owned cells, exchanges halos with the stored plan, verifies the
// halo values against phi(cell centre), and reduces the owned volume.
#include <fvm_mesh/fvm_mesh.hpp>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include <mpi.h>

static double phi(const double* x) { return std::sin(x[0]) + 0.3 * x[1] * x[1] + x[2]; }

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int rc = 0;
    try {
        if (argc < 2) throw std::runtime_error("usage: halo_mpi <prefix>");
        const auto m = fvm_mesh::load_mesh(std::string(argv[1]) + ".rank" + std::to_string(rank) + ".npz");
        if (!m.partition || m.partition->rank != rank || m.partition->n_ranks != size)
            throw std::runtime_error("mesh file does not match the MPI communicator");
        const auto& plan = m.partition->comm;
        const std::size_t n_owned = m.n_owned_cells();

        std::vector<double> f(m.n_cells, -1e300);
        for (std::size_t c = 0; c < n_owned; ++c) f[c] = phi(&m.cell_centers[3 * c]);

        // pack -> Irecv/Isend per neighbour -> unpack (same algorithm as the Python HaloExchanger)
        std::vector<double> sbuf(plan.send.indices.size()), rbuf(plan.recv.indices.size());
        for (std::size_t i = 0; i < sbuf.size(); ++i) sbuf[i] = f[plan.send.indices[i]];
        std::vector<MPI_Request> reqs;
        for (std::size_t k = 0; k < plan.neighbor_ranks.size(); ++k) {
            const int nb = static_cast<int>(plan.neighbor_ranks[k]);
            if (plan.recv.row_size(k)) {
                reqs.emplace_back();
                MPI_Irecv(rbuf.data() + plan.recv.offsets[k], static_cast<int>(plan.recv.row_size(k)), MPI_DOUBLE, nb, 7001,
                          MPI_COMM_WORLD, &reqs.back());
            }
        }
        for (std::size_t k = 0; k < plan.neighbor_ranks.size(); ++k) {
            const int nb = static_cast<int>(plan.neighbor_ranks[k]);
            if (plan.send.row_size(k)) {
                reqs.emplace_back();
                MPI_Isend(sbuf.data() + plan.send.offsets[k], static_cast<int>(plan.send.row_size(k)), MPI_DOUBLE, nb, 7001,
                          MPI_COMM_WORLD, &reqs.back());
            }
        }
        MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
        for (std::size_t i = 0; i < rbuf.size(); ++i) f[plan.recv.indices[i]] = rbuf[i];

        double err = 0;
        for (std::size_t c = 0; c < m.n_cells; ++c) err = std::max(err, std::fabs(f[c] - phi(&m.cell_centers[3 * c])));
        double vol = 0;
        for (std::size_t c = 0; c < n_owned; ++c) vol += m.cell_volumes[c];
        double total = 0;
        MPI_Allreduce(&vol, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if (err > 1e-14) throw std::runtime_error("halo values wrong, max error " + std::to_string(err));
        std::printf("CPP_RANK_OK %d halo=%zu total_volume=%.12g\n", rank, m.n_halo_cells(), total);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rank %d: %s\n", rank, e.what());
        rc = 1;
    }
    MPI_Finalize();
    return rc;
}
