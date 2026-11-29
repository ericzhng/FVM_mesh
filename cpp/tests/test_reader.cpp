// Usage: test_reader <mesh.npz> <expected.txt>
// expected.txt: "key value" lines written by tests/core/test_cpp.py; compares them with values
// recomputed from the C++ data model, and checks cell closure sum(sign * Sf) = 0.
#include <fvm_mesh/fvm_mesh.hpp>

#include <cstdio>
#include <iostream>
#include <map>
#include <sstream>

using fvm_mesh::Mesh;

static std::map<std::string, double> measure(const Mesh& m) {
    std::map<std::string, double> v;
    v["dim"] = m.dim;
    v["n_nodes"] = static_cast<double>(m.n_nodes);
    v["n_cells"] = static_cast<double>(m.n_cells);
    v["n_faces"] = static_cast<double>(m.n_faces);
    v["n_internal_faces"] = static_cast<double>(m.n_internal_faces);
    double vol = 0, area = 0, w = 0, sfx = 0, so = 0, sn = 0, sfn = 0;
    const std::size_t nown = m.n_owned_cells();
    for (std::size_t c = 0; c < nown; ++c) vol += m.cell_volumes[c];
    for (std::size_t f = 0; f < m.n_faces; ++f) { area += m.face_areas[f]; sfx += m.face_sf[3 * f]; so += m.owner[f]; }
    for (auto x : m.neighbour) sn += x;
    for (auto x : m.face_nodes.indices) sfn += x;
    if (!m.face_weights.empty()) for (auto x : m.face_weights) w += x;
    v["sum_volume"] = vol; v["sum_area"] = area; v["sum_weights"] = w; v["sum_sfx"] = sfx;
    v["sum_owner"] = so; v["sum_neighbour"] = sn; v["sum_face_node_ids"] = sfn;
    double shift = 0, off = 0, nper = 0;
    for (auto x : m.face_shift) shift += std::fabs(x);
    for (const auto& q : m.periodic) { off += std::fabs(q.offset[0]) + std::fabs(q.offset[1]) + std::fabs(q.offset[2]); nper += static_cast<double>(q.n_faces); }
    v["sum_abs_shift"] = shift; v["sum_abs_offset"] = off; v["n_periodic_faces"] = nper;
    v["n_periodic_pairs"] = static_cast<double>(m.periodic.size());
    v["n_patches"] = static_cast<double>(m.patches.size());
    for (const auto& p : m.patches) { v["patch_size." + p.name] = static_cast<double>(p.size); v["patch_start." + p.name] = static_cast<double>(p.start); }
    for (const auto& z : m.cell_zones) v["zone." + z.first] = static_cast<double>(z.second.size());
    if (m.partition) {
        const auto& p = *m.partition;
        v["rank"] = p.rank; v["n_ranks"] = p.n_ranks; v["n_owned"] = static_cast<double>(p.n_owned_cells);
        v["n_inner"] = static_cast<double>(p.n_inner_cells); v["n_halo"] = static_cast<double>(m.n_halo_cells());
        v["n_neighbors"] = static_cast<double>(p.comm.neighbor_ranks.size());
        double gid = 0, snd = 0, rcv = 0;
        for (auto g : p.cell_gid) gid += static_cast<double>(g);
        for (auto x : p.comm.send.indices) snd += x;
        for (auto x : p.comm.recv.indices) rcv += x;
        v["sum_cell_gid"] = gid; v["sum_send"] = snd; v["sum_recv"] = rcv;
        v["n_interface_ranks"] = static_cast<double>(p.interface_ranks.size());
    }
    return v;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: test_reader mesh.npz expected.txt\n"; return 2; }
    int bad = 0;
    try {
        const Mesh m = fvm_mesh::load_mesh(argv[1]);

        // closure of every owned cell: sum over its faces of sign * Sf must vanish
        double worst = 0;
        for (std::size_t c = 0; c < m.n_owned_cells(); ++c) {
            double s[3] = {0, 0, 0}, mag = 0;
            for (std::int64_t k = m.cell_faces.offsets[c]; k < m.cell_faces.offsets[c + 1]; ++k) {
                const auto f = static_cast<std::size_t>(m.cell_faces.indices[k]);
                for (int d = 0; d < 3; ++d) s[d] += m.cell_face_signs[k] * m.face_sf[3 * f + d];
                mag += m.face_areas[f];
            }
            worst = std::max(worst, std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]) / mag);
        }
        if (worst > 1e-12) { std::cerr << "cells not closed: " << worst << "\n"; ++bad; }

        const auto got = measure(m);
        std::ifstream in(argv[2]);
        std::string key; double want; int n = 0;
        while (in >> key >> want) {
            ++n;
            auto it = got.find(key);
            if (it == got.end()) { std::cerr << "missing value for " << key << "\n"; ++bad; continue; }
            const double tol = 1e-10 * std::max(1.0, std::fabs(want));
            if (std::fabs(it->second - want) > tol) {
                std::cerr << key << ": got " << it->second << ", expected " << want << "\n"; ++bad;
            }
        }
        if (n == 0) { std::cerr << "no expected values\n"; ++bad; }
        std::cout << "checked " << n << " values, " << bad << " mismatches\n";
    } catch (const std::exception& e) {
        std::cerr << "exception: " << e.what() << "\n";
        return 1;
    }
    return bad == 0 ? 0 : 1;
}
