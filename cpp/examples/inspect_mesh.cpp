// Print a summary of a mesh file: inspect_mesh case.rank0.npz
#include <fvm_mesh/fvm_mesh.hpp>
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "usage: inspect_mesh file.npz\n"; return 2; }
    try {
        const auto m = fvm_mesh::load_mesh(argv[1]);
        double vol = 0;
        for (std::size_t c = 0; c < m.n_owned_cells(); ++c) vol += m.cell_volumes[c];
        std::cout << m.dim << "D mesh: " << m.n_cells << " cells, " << m.n_faces << " faces ("
                  << m.n_internal_faces << " internal), " << m.n_nodes << " nodes\nowned volume " << vol << "\n";
        for (const auto& p : m.patches) std::cout << "  patch " << p.name << " [" << p.kind << "]: " << p.size << " faces\n";
        for (const auto& z : m.cell_zones) std::cout << "  zone " << z.first << ": " << z.second.size() << " cells\n";
        if (m.partition) {
            const auto& p = *m.partition;
            std::cout << "rank " << p.rank << "/" << p.n_ranks << ": owned " << p.n_owned_cells << " (inner "
                      << p.n_inner_cells << "), halo " << m.n_halo_cells() << ", neighbours:";
            for (auto r : p.comm.neighbor_ranks) std::cout << ' ' << r;
            std::cout << "\n";
        }
    } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
}
