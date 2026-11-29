// fvm_mesh.hpp - single-header C++17 reader for fvm_mesh ".npz" mesh files (schema v1).
//
// Reads the files written by fvm_mesh.save_mesh() / save_decomposition(): a face-based
// owner/neighbour mesh in flat CSR arrays, with geometry and (for rank-local meshes) the
// halo communication plan.  No dependencies; define FVM_MESH_USE_ZLIB (and link -lz) to also
// read compressed archives (the default of save_mesh); or write with save_mesh(compress=False).
//
//   #include <fvm_mesh/fvm_mesh.hpp>
//   auto m = fvm_mesh::load_mesh("case.rank3.npz");
//   for (std::size_t f = 0; f < m.n_internal_faces; ++f) { int o = m.owner[f], n = m.neighbour[f]; ... }
//
// Layout (see the Python docs): faces = [internal | patch 0 | patch 1 | ...]; face_sf points
// from owner to neighbour; vectors are stored row-major as (n, 3).  The arrays are plain
// std::vectors; copy `.data()` to the GPU (cudaMemcpy) or wrap them in your own views.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef FVM_MESH_USE_ZLIB
#include <zlib.h>
#endif

namespace fvm_mesh {

constexpr int kSupportedFormatVersion = 1;

// ------------------------------------------------------------------------ data model
struct Csr {
    std::vector<std::int64_t> offsets{0};
    std::vector<std::int32_t> indices;

    std::size_t size() const { return offsets.size() - 1; }
    std::size_t row_size(std::size_t i) const { return static_cast<std::size_t>(offsets[i + 1] - offsets[i]); }
    const std::int32_t* row(std::size_t i) const { return indices.data() + offsets[i]; }
};

struct Patch {
    std::string name, kind;
    std::int64_t start = 0, size = 0, tag = 0;
};

// Halo plan: row k belongs to neighbor_ranks[k]; `send` = owned local cells, `recv` = local
// halo cells.  Both sides are sorted by global cell id, so the k-th entries pair up.
struct CommPlan {
    std::vector<std::int64_t> neighbor_ranks;
    Csr send, recv;
};

struct PartitionInfo {
    int rank = 0, n_ranks = 1;
    std::int64_t n_global_cells = 0;
    std::size_t n_owned_cells = 0, n_inner_cells = 0, n_inner_faces = 0;
    std::vector<std::int64_t> cell_gid, node_gid, face_gid;
    std::vector<std::int32_t> halo_owner, halo_layer;
    CommPlan comm;
    std::vector<std::int64_t> interface_ranks, interface_offsets;  // face ranges of interface faces
};

// Merged periodic pair: x_B = x_A + offset (faces of both patches are internal faces now).
struct PeriodicPair {
    std::string name_a, name_b;
    double offset[3] = {0, 0, 0};
    std::int64_t n_faces = 0;
};

struct Mesh {
    int dim = 0;
    std::size_t n_nodes = 0, n_cells = 0, n_faces = 0, n_internal_faces = 0;

    std::vector<double> nodes;                // (n_nodes, 3)
    std::vector<std::int16_t> cell_types;     // gmsh element type ids
    Csr cell_nodes, face_nodes, cell_faces;   // cell_faces: faces of each cell, ascending face id
    std::vector<std::int8_t> cell_face_signs; // per cell_faces entry: +1 owner, -1 neighbour
    std::vector<std::int32_t> owner;          // (n_faces)
    std::vector<std::int32_t> neighbour;      // (n_internal_faces)

    std::vector<double> face_centers, face_sf;           // (n_faces, 3)
    std::vector<double> face_areas;                      // (n_faces)
    std::vector<double> face_d;                          // (n_faces, 3) owner centre -> neighbour / face centre
    std::vector<double> face_weights, face_delta_coeffs, face_nonorth_delta_coeffs;  // (n_faces)
    std::vector<double> face_non_orthogonality, face_skewness;                      // (n_faces)
    std::vector<double> cell_centers;  // (n_cells, 3)
    std::vector<double> cell_volumes;  // (n_cells)

    // Periodic meshes: for each internal face the vector added to the *neighbour* cell centre to get
    // its image next to the owner (zero for ordinary faces). Empty when the mesh has no periodic faces.
    // face_d, face_weights, ... already account for it.
    std::vector<double> face_shift;  // (n_internal_faces, 3) or empty
    std::vector<PeriodicPair> periodic;

    std::vector<Patch> patches;
    std::map<std::string, std::vector<std::int32_t>> cell_zones;
    std::optional<PartitionInfo> partition;

    std::size_t n_owned_cells() const { return partition ? partition->n_owned_cells : n_cells; }
    std::size_t n_halo_cells() const { return n_cells - n_owned_cells(); }
    std::size_t n_boundary_faces() const { return n_faces - n_internal_faces; }
    const Patch& patch(const std::string& name) const {
        for (const auto& p : patches)
            if (p.name == name) return p;
        throw std::out_of_range("fvm_mesh: no patch named '" + name + "'");
    }
};

// ---------------------------------------------------------------------------- internals
namespace detail {

[[noreturn]] inline void fail(const std::string& msg) { throw std::runtime_error("fvm_mesh: " + msg); }

inline std::uint16_t rd16(const std::uint8_t* p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }
inline std::uint32_t rd32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}
inline std::uint64_t rd64(const std::uint8_t* p) {
    return static_cast<std::uint64_t>(rd32(p)) | (static_cast<std::uint64_t>(rd32(p + 4)) << 32);
}

inline bool host_is_little_endian() {
    const std::uint16_t x = 1;
    std::uint8_t b;
    std::memcpy(&b, &x, 1);
    return b == 1;
}

// One parsed .npy array (little-endian, C order).
struct Npy {
    char kind = 'f';          // 'f' float, 'i' signed, 'u' unsigned, 'b' bool, 'U' unicode
    std::size_t itemsize = 8; // bytes per element (for 'U': 4 * characters)
    std::vector<std::size_t> shape;
    std::vector<std::uint8_t> data;

    std::size_t count() const {
        std::size_t n = 1;
        for (auto s : shape) n *= s;
        return n;
    }

    template <class T>
    std::vector<T> as() const {
        if (kind == 'U') fail("string array requested as numbers");
        const std::size_t n = count();
        std::vector<T> out(n);
        const std::uint8_t* p = data.data();
        for (std::size_t i = 0; i < n; ++i, p += itemsize) out[i] = load<T>(p);
        return out;
    }

    template <class T>
    T scalar() const {
        if (count() != 1) fail("expected a scalar array");
        return load<T>(data.data());
    }

    std::string str() const {  // 0-d unicode array -> UTF-8 (BMP + ASCII)
        if (kind != 'U') fail("not a string array");
        std::string s;
        for (std::size_t i = 0; i + 3 < data.size() && i < itemsize; i += 4) {
            std::uint32_t c = rd32(data.data() + i);
            if (c == 0) break;
            if (c < 0x80) s += static_cast<char>(c);
            else if (c < 0x800) { s += static_cast<char>(0xC0 | (c >> 6)); s += static_cast<char>(0x80 | (c & 0x3F)); }
            else if (c < 0x10000) { s += static_cast<char>(0xE0 | (c >> 12)); s += static_cast<char>(0x80 | ((c >> 6) & 0x3F)); s += static_cast<char>(0x80 | (c & 0x3F)); }
            else { s += static_cast<char>(0xF0 | (c >> 18)); s += static_cast<char>(0x80 | ((c >> 12) & 0x3F)); s += static_cast<char>(0x80 | ((c >> 6) & 0x3F)); s += static_cast<char>(0x80 | (c & 0x3F)); }
        }
        return s;
    }

private:
    template <class T>
    T load(const std::uint8_t* p) const {
        switch (kind) {
            case 'f':
                if (itemsize == 8) { double v; std::memcpy(&v, p, 8); return static_cast<T>(v); }
                if (itemsize == 4) { float v; std::memcpy(&v, p, 4); return static_cast<T>(v); }
                break;
            case 'i':
                switch (itemsize) {
                    case 1: { std::int8_t v; std::memcpy(&v, p, 1); return static_cast<T>(v); }
                    case 2: { std::int16_t v; std::memcpy(&v, p, 2); return static_cast<T>(v); }
                    case 4: { std::int32_t v; std::memcpy(&v, p, 4); return static_cast<T>(v); }
                    case 8: { std::int64_t v; std::memcpy(&v, p, 8); return static_cast<T>(v); }
                }
                break;
            case 'u': case 'b':
                switch (itemsize) {
                    case 1: return static_cast<T>(*p);
                    case 2: return static_cast<T>(rd16(p));
                    case 4: return static_cast<T>(rd32(p));
                    case 8: return static_cast<T>(rd64(p));
                }
                break;
        }
        fail("unsupported array dtype");
    }
};

inline Npy parse_npy(const std::uint8_t* d, std::size_t n, const std::string& what) {
    if (n < 10 || std::memcmp(d, "\x93NUMPY", 6) != 0) fail(what + ": not an .npy array");
    const int major = d[6];
    std::size_t hlen, hoff;
    if (major == 1) { hlen = rd16(d + 8); hoff = 10; }
    else if (major == 2 || major == 3) { hlen = rd32(d + 8); hoff = 12; }
    else fail(what + ": unsupported .npy version");
    if (hoff + hlen > n) fail(what + ": truncated .npy header");
    const std::string h(reinterpret_cast<const char*>(d + hoff), hlen);

    auto value_after = [&](const std::string& key) -> std::string {
        auto k = h.find("'" + key + "'");
        if (k == std::string::npos) fail(what + ": header lacks " + key);
        auto c = h.find(':', k);
        return h.substr(c + 1);
    };

    Npy a;
    {  // descr
        std::string v = value_after("descr");
        auto q1 = v.find('\''), q2 = v.find('\'', q1 + 1);
        std::string descr = v.substr(q1 + 1, q2 - q1 - 1);
        if (descr.size() < 2) fail(what + ": bad dtype " + descr);
        const char order = descr[0];
        if (order == '>' ) fail(what + ": big-endian data is not supported");
        a.kind = descr[1];
        if (a.kind == 'U') a.itemsize = 4 * static_cast<std::size_t>(std::stoul(descr.substr(2)));
        else a.itemsize = static_cast<std::size_t>(std::stoul(descr.substr(2)));
        if (a.kind != 'f' && a.kind != 'i' && a.kind != 'u' && a.kind != 'b' && a.kind != 'U')
            fail(what + ": unsupported dtype " + descr);
    }
    {  // fortran_order
        std::string v = value_after("fortran_order");
        auto p = v.find_first_not_of(' ');
        if (v.compare(p, 4, "True") == 0) fail(what + ": Fortran-ordered arrays are not supported");
    }
    {  // shape
        std::string v = value_after("shape");
        auto open = v.find('('), close = v.find(')');
        std::string t = v.substr(open + 1, close - open - 1);
        std::size_t i = 0;
        while (i < t.size()) {
            while (i < t.size() && (t[i] == ' ' || t[i] == ',')) ++i;
            if (i >= t.size()) break;
            std::size_t j = i;
            while (j < t.size() && std::isdigit(static_cast<unsigned char>(t[j]))) ++j;
            if (j == i) fail(what + ": bad shape");
            a.shape.push_back(std::stoull(t.substr(i, j - i)));
            i = j;
        }
    }
    std::size_t bytes = a.itemsize;
    for (auto dimsz : a.shape) {
        if (dimsz != 0 && bytes > n / dimsz) fail(what + ": array larger than its container");
        bytes *= dimsz;
    }
    if (a.itemsize == 0 || hoff + hlen + bytes > n) fail(what + ": truncated array data");
    a.data.assign(d + hoff + hlen, d + hoff + hlen + bytes);
    return a;
}

// Minimal zip reader (stored and, with zlib, deflated members; zip64 aware).
class Zip {
public:
    explicit Zip(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) fail("cannot open " + path);
        const std::streamsize size = f.tellg();
        buf_.resize(static_cast<std::size_t>(size));
        f.seekg(0);
        f.read(reinterpret_cast<char*>(buf_.data()), size);
        if (!f) fail("cannot read " + path);
        index();
    }

    bool has(const std::string& key) const { return entries_.count(key + ".npy") != 0; }

    std::vector<std::string> keys() const {
        std::vector<std::string> k;
        for (const auto& e : entries_) k.push_back(e.first.substr(0, e.first.size() - 4));
        return k;
    }

    Npy get(const std::string& key) const {
        auto it = entries_.find(key + ".npy");
        if (it == entries_.end()) fail("missing array '" + key + "'");
        const Entry& e = it->second;
        const std::uint8_t* h = buf_.data() + e.local_offset;
        if (e.local_offset > buf_.size() || buf_.size() - e.local_offset < 30 || rd32(h) != 0x04034b50)
            fail("bad local header for " + key);
        const std::size_t start = e.local_offset + 30 + rd16(h + 26) + rd16(h + 28);
        if (start > buf_.size() || e.comp_size > buf_.size() - start) fail("truncated member " + key);
        const std::uint8_t* p = buf_.data() + start;
        if (e.method == 0) {
            if (e.size > e.comp_size) fail("inconsistent sizes for " + key);
            return parse_npy(p, static_cast<std::size_t>(e.size), key);
        }
#ifdef FVM_MESH_USE_ZLIB
        if (e.method == 8) {
            std::vector<std::uint8_t> out(e.size);
            z_stream zs{};
            if (inflateInit2(&zs, -15) != Z_OK) fail("zlib init failed");
            zs.next_in = const_cast<std::uint8_t*>(p);
            zs.avail_in = static_cast<uInt>(e.comp_size);
            zs.next_out = out.data();
            zs.avail_out = static_cast<uInt>(out.size());
            // sizes above 4 GiB would need chunked inflate; meshes per rank are far below that
            if (e.size > 0xFFFFFFFFull || e.comp_size > 0xFFFFFFFFull) fail("member too large for one-shot inflate");
            int rc = inflate(&zs, Z_FINISH);
            inflateEnd(&zs);
            if (rc != Z_STREAM_END) fail("corrupt compressed member " + key);
            return parse_npy(out.data(), out.size(), key);
        }
#else
        if (e.method == 8)
            fail("'" + key + "' is deflate-compressed: build with -DFVM_MESH_USE_ZLIB (and link zlib) "
                 "or write the mesh with save_mesh(..., compress=False)");
#endif
        fail("unsupported zip compression method for " + key);
    }

private:
    struct Entry { std::uint64_t local_offset, comp_size, size; std::uint16_t method; };
    std::vector<std::uint8_t> buf_;
    std::map<std::string, Entry> entries_;

    void index() {
        if (buf_.size() < 22) fail("file too small to be a zip archive");
        std::size_t eocd = std::string::npos;
        const std::size_t lo = buf_.size() > 22 + 65535 ? buf_.size() - 22 - 65535 : 0;
        for (std::size_t i = buf_.size() - 22 + 1; i-- > lo;)
            if (rd32(buf_.data() + i) == 0x06054b50) { eocd = i; break; }
        if (eocd == std::string::npos) fail("not a zip archive (no end-of-central-directory)");
        const std::uint8_t* e = buf_.data() + eocd;
        std::uint64_t count = rd16(e + 10), cd_off = rd32(e + 16);
        if (count == 0xFFFF || cd_off == 0xFFFFFFFFull) {  // zip64
            if (eocd < 20 || rd32(buf_.data() + eocd - 20) != 0x07064b50) fail("bad zip64 locator");
            std::uint64_t off64 = rd64(buf_.data() + eocd - 20 + 8);
            if (off64 > buf_.size() || buf_.size() - off64 < 56) fail("bad zip64 end record");
            const std::uint8_t* z = buf_.data() + off64;
            if (rd32(z) != 0x06064b50) fail("bad zip64 end record");
            count = rd64(z + 32);
            cd_off = rd64(z + 48);
        }
        if (cd_off > buf_.size() || count > buf_.size() / 46) fail("corrupt central directory");
        std::size_t p = static_cast<std::size_t>(cd_off);
        for (std::uint64_t i = 0; i < count; ++i) {
            if (buf_.size() - p < 46 || rd32(buf_.data() + p) != 0x02014b50) fail("corrupt central directory");
            const std::uint8_t* c = buf_.data() + p;
            Entry en{};
            en.method = rd16(c + 10);
            en.comp_size = rd32(c + 20);
            en.size = rd32(c + 24);
            en.local_offset = rd32(c + 42);
            const std::size_t nlen = rd16(c + 28), xlen = rd16(c + 30), clen = rd16(c + 32);
            if (buf_.size() - p < 46 + nlen + xlen + clen) fail("corrupt central directory entry");
            std::string name(reinterpret_cast<const char*>(c + 46), nlen);
            const std::uint8_t* x = c + 46 + nlen;
            for (std::size_t q = 0; q + 4 <= xlen;) {  // zip64 extended information
                const std::uint16_t id = rd16(x + q), sz = rd16(x + q + 2);
                if (q + 4 + sz > xlen) fail("corrupt zip extra field");
                if (id == 0x0001) {
                    std::size_t o = q + 4;
                    auto take64 = [&](std::uint64_t& dst) {
                        if (o + 8 > q + 4 + sz) fail("corrupt zip64 extra field");
                        dst = rd64(x + o);
                        o += 8;
                    };
                    if (en.size == 0xFFFFFFFFull) take64(en.size);
                    if (en.comp_size == 0xFFFFFFFFull) take64(en.comp_size);
                    if (en.local_offset == 0xFFFFFFFFull) take64(en.local_offset);
                }
                q += 4 + sz;
            }
            entries_[name] = en;
            p += 46 + nlen + xlen + clen;
        }
    }
};

// Parser for the patches_json schema: [{"name": "...", "kind": "...", "start": 0, ...}, ...]
inline std::vector<Patch> parse_patches(const std::string& s) {
    std::vector<Patch> out;
    std::size_t i = 0;
    auto at = [&]() -> char {
        if (i >= s.size()) fail("patches_json: unexpected end");
        return s[i];
    };
    auto skip = [&] { while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i; };
    auto str = [&]() {
        if (at() != '"') fail("patches_json: expected string");
        std::string r;
        for (++i; at() != '"'; ++i) {
            if (s[i] == '\\') {
                ++i;
                switch (at()) {
                    case 'n': r += '\n'; break;
                    case 't': r += '\t'; break;
                    case 'u': {
                        if (i + 4 >= s.size()) fail("patches_json: bad escape");
                        r += static_cast<char>(std::stoi(s.substr(i + 1, 4), nullptr, 16));
                        i += 4;
                        break;
                    }
                    default: r += s[i];
                }
            } else r += s[i];
        }
        ++i;
        return r;
    };
    skip();
    if (at() != '[') fail("patches_json: expected array");
    ++i; skip();
    while (at() != ']') {
        if (at() != '{') fail("patches_json: expected object");
        ++i;
        Patch p;
        while (true) {
            skip();
            if (at() == '}') { ++i; break; }
            std::string key = str();
            skip();
            if (at() != ':') fail("patches_json: expected ':'");
            ++i; skip();
            if (at() == '"') {
                std::string v = str();
                if (key == "name") p.name = v; else if (key == "kind") p.kind = v;
            } else {
                std::size_t j = i;
                while (j < s.size() && (std::isdigit(static_cast<unsigned char>(s[j])) || s[j] == '-' || s[j] == '+')) ++j;
                if (j == i) fail("patches_json: expected number");
                const std::int64_t v = std::stoll(s.substr(i, j - i));
                i = j;
                if (key == "start") p.start = v; else if (key == "size") p.size = v; else if (key == "tag") p.tag = v;
            }
            skip();
            if (at() == ',') ++i;
        }
        out.push_back(p);
        skip();
        if (at() == ',') ++i;
        skip();
    }
    return out;
}

// CSR with monotone offsets, exactly `rows` rows (if rows >= 0), every index in [0, bound) (if bound >= 0).
inline Csr check_csr(Csr c, const std::string& name, std::int64_t rows, std::int64_t bound) {
    if (c.offsets.empty() || c.offsets.front() != 0 || c.offsets.back() != static_cast<std::int64_t>(c.indices.size()))
        fail("inconsistent CSR '" + name + "'");
    if (rows >= 0 && static_cast<std::int64_t>(c.size()) != rows) fail("CSR '" + name + "' has the wrong number of rows");
    for (std::size_t i = 0; i + 1 < c.offsets.size(); ++i)
        if (c.offsets[i] > c.offsets[i + 1]) fail("CSR '" + name + "' offsets are not monotone");
    if (bound >= 0)
        for (auto x : c.indices) if (x < 0 || x >= bound) fail("CSR '" + name + "' index out of range");
    return c;
}

// Parser for periodic_json: [{"name_a": "...", "name_b": "...", "offset": [x, y, z], "n_faces": N}, ...]
inline std::vector<PeriodicPair> parse_periodic(const std::string& s) {
    std::vector<PeriodicPair> out;
    std::size_t i = 0;
    auto at = [&]() -> char {
        if (i >= s.size()) fail("periodic_json: unexpected end");
        return s[i];
    };
    auto skip = [&] { while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i; };
    auto str = [&]() {
        if (at() != '"') fail("periodic_json: expected string");
        std::string r;
        for (++i; at() != '"'; ++i) r += (s[i] == '\\' && i + 1 < s.size()) ? s[++i] : s[i];
        ++i;
        return r;
    };
    auto number = [&]() {
        std::size_t j = i;
        while (j < s.size() && (std::isdigit(static_cast<unsigned char>(s[j])) || std::strchr("+-.eE", s[j]))) ++j;
        if (j == i) fail("periodic_json: expected number");
        const double v = std::stod(s.substr(i, j - i));
        i = j;
        return v;
    };
    skip();
    if (at() != '[') fail("periodic_json: expected array");
    ++i; skip();
    while (at() != ']') {
        if (at() != '{') fail("periodic_json: expected object");
        ++i;
        PeriodicPair p;
        while (true) {
            skip();
            if (at() == '}') { ++i; break; }
            const std::string key = str();
            skip();
            if (at() != ':') fail("periodic_json: expected ':'");
            ++i; skip();
            if (at() == '"') {
                const std::string v = str();
                if (key == "name_a") p.name_a = v; else if (key == "name_b") p.name_b = v;
            } else if (at() == '[') {
                ++i;
                for (int k = 0; k < 3; ++k) {
                    skip();
                    const double v = number();
                    if (key == "offset") p.offset[k] = v;
                    skip();
                    if (at() == ',') ++i;
                }
                skip();
                if (at() != ']') fail("periodic_json: offset must have 3 entries");
                ++i;
            } else {
                const double v = number();
                if (key == "n_faces") p.n_faces = static_cast<std::int64_t>(v);
            }
            skip();
            if (at() == ',') ++i;
        }
        out.push_back(p);
        skip();
        if (at() == ',') ++i;
        skip();
    }
    return out;
}

inline Csr load_csr(const Zip& z, const std::string& prefix, std::int64_t rows = -1, std::int64_t bound = -1) {
    Csr c;
    c.offsets = z.get(prefix + "_offsets").as<std::int64_t>();
    c.indices = z.get(prefix + "_indices").as<std::int32_t>();
    return check_csr(std::move(c), prefix, rows, bound);
}

inline Csr build_cell_faces(const Mesh& m, std::vector<std::int8_t>& signs) {
    Csr c;
    c.offsets.assign(m.n_cells + 1, 0);
    for (std::size_t f = 0; f < m.n_faces; ++f) ++c.offsets[m.owner[f] + 1];
    for (std::size_t f = 0; f < m.n_internal_faces; ++f) ++c.offsets[m.neighbour[f] + 1];
    for (std::size_t i = 0; i < m.n_cells; ++i) c.offsets[i + 1] += c.offsets[i];
    c.indices.resize(static_cast<std::size_t>(c.offsets.back()));
    signs.resize(c.indices.size());
    std::vector<std::int64_t> fill(c.offsets.begin(), c.offsets.end() - 1);
    // ascending face id per cell: owner contributions and neighbour contributions interleave by face
    for (std::size_t f = 0; f < m.n_faces; ++f) {
        auto o = fill[m.owner[f]]++;
        c.indices[o] = static_cast<std::int32_t>(f); signs[o] = 1;
        if (f < m.n_internal_faces) {
            auto n = fill[m.neighbour[f]]++;
            c.indices[n] = static_cast<std::int32_t>(f); signs[n] = -1;
        }
    }
    return c;
}

}  // namespace detail

// -------------------------------------------------------------------------------- API
// Load a mesh (global or rank-local).  Throws std::runtime_error on any inconsistency.
inline Mesh load_mesh(const std::string& path) {
    using detail::fail;
    if (!detail::host_is_little_endian()) fail("big-endian hosts are not supported");
    const detail::Zip z(path);

    const int version = z.get("format_version").scalar<int>();
    if (version != kSupportedFormatVersion)
        fail("unsupported mesh format version " + std::to_string(version));

    Mesh m;
    m.dim = z.get("dim").scalar<int>();
    if (m.dim != 2 && m.dim != 3) fail("dim must be 2 or 3");
    m.nodes = z.get("nodes").as<double>();
    if (m.nodes.size() % 3 != 0) fail("nodes must have shape (n, 3)");
    m.n_nodes = m.nodes.size() / 3;
    m.cell_types = z.get("cell_types").as<std::int16_t>();
    m.cell_nodes = detail::load_csr(z, "cell_nodes", static_cast<std::int64_t>(m.cell_types.size()),
                                    static_cast<std::int64_t>(m.n_nodes));
    m.face_nodes = detail::load_csr(z, "face_nodes", -1, static_cast<std::int64_t>(m.n_nodes));
    m.owner = z.get("owner").as<std::int32_t>();
    m.neighbour = z.get("neighbour").as<std::int32_t>();
    m.face_centers = z.get("face_centers").as<double>();
    m.face_sf = z.get("face_sf").as<double>();
    m.cell_centers = z.get("cell_centers").as<double>();
    m.cell_volumes = z.get("cell_volumes").as<double>();

    m.n_cells = m.cell_nodes.size();
    m.n_faces = m.face_nodes.size();
    m.n_internal_faces = m.neighbour.size();
    if (m.owner.size() != m.n_faces || m.face_sf.size() != 3 * m.n_faces || m.face_centers.size() != 3 * m.n_faces ||
        m.cell_volumes.size() != m.n_cells || m.cell_centers.size() != 3 * m.n_cells || m.n_internal_faces > m.n_faces)
        fail("array sizes are inconsistent");
    for (auto c : m.owner) if (c < 0 || static_cast<std::size_t>(c) >= m.n_cells) fail("owner index out of range");
    for (auto c : m.neighbour) if (c < 0 || static_cast<std::size_t>(c) >= m.n_cells) fail("neighbour index out of range");

    if (z.has("cell_faces_offsets") && z.has("cell_face_signs")) {
        m.cell_faces = detail::load_csr(z, "cell_faces", static_cast<std::int64_t>(m.n_cells),
                                        static_cast<std::int64_t>(m.n_faces));
        m.cell_face_signs = z.get("cell_face_signs").as<std::int8_t>();
        if (m.cell_face_signs.size() != m.cell_faces.indices.size()) fail("cell_face_signs size mismatch");
    } else {
        m.cell_faces = detail::build_cell_faces(m, m.cell_face_signs);
    }

    m.face_areas.resize(m.n_faces);
    for (std::size_t f = 0; f < m.n_faces; ++f)
        m.face_areas[f] = std::sqrt(m.face_sf[3 * f] * m.face_sf[3 * f] + m.face_sf[3 * f + 1] * m.face_sf[3 * f + 1] +
                                    m.face_sf[3 * f + 2] * m.face_sf[3 * f + 2]);
    auto opt = [&](const char* key, std::vector<double>& dst, std::size_t per_face) {
        if (!z.has(key)) return;
        dst = z.get(key).as<double>();
        if (dst.size() != per_face * m.n_faces) fail(std::string("array '") + key + "' has the wrong size");
    };
    opt("face_d", m.face_d, 3);
    opt("face_weights", m.face_weights, 1);
    opt("face_delta_coeffs", m.face_delta_coeffs, 1);
    opt("face_nonorth_delta_coeffs", m.face_nonorth_delta_coeffs, 1);
    opt("face_non_orthogonality", m.face_non_orthogonality, 1);
    opt("face_skewness", m.face_skewness, 1);

    if (z.has("face_shift")) {
        m.face_shift = z.get("face_shift").as<double>();
        if (m.face_shift.size() != 3 * m.n_internal_faces) fail("face_shift has the wrong size");
        m.periodic = detail::parse_periodic(z.get("periodic_json").str());
    }
    m.patches = detail::parse_patches(z.get("patches_json").str());
    for (const auto& p : m.patches)
        if (p.start < 0 || p.size < 0 || static_cast<std::size_t>(p.start + p.size) > m.n_faces)
            fail("patch '" + p.name + "' is out of range");
    for (const auto& key : z.keys())
        if (key.rfind("zone__", 0) == 0) {
            auto ids = z.get(key).as<std::int32_t>();
            for (auto c : ids)
                if (c < 0 || static_cast<std::size_t>(c) >= m.n_cells) fail("zone cell index out of range");
            m.cell_zones[key.substr(6)] = std::move(ids);
        }

    if (z.has("part_scalars")) {
        PartitionInfo p;
        const auto s = z.get("part_scalars").as<std::int64_t>();
        p.rank = static_cast<int>(s[0]);
        p.n_ranks = static_cast<int>(s[1]);
        p.n_global_cells = s[2];
        p.n_owned_cells = static_cast<std::size_t>(s[3]);
        p.n_inner_cells = static_cast<std::size_t>(s[4]);
        p.n_inner_faces = static_cast<std::size_t>(s[5]);
        p.cell_gid = z.get("part_cell_gid").as<std::int64_t>();
        p.node_gid = z.get("part_node_gid").as<std::int64_t>();
        p.face_gid = z.get("part_face_gid").as<std::int64_t>();
        p.halo_owner = z.get("part_halo_owner").as<std::int32_t>();
        p.halo_layer = z.get("part_halo_layer").as<std::int32_t>();
        p.comm.neighbor_ranks = z.get("part_comm_ranks").as<std::int64_t>();
        const auto nr = static_cast<std::int64_t>(p.comm.neighbor_ranks.size());
        p.comm.send = detail::load_csr(z, "part_comm_send", nr, static_cast<std::int64_t>(m.n_cells));
        p.comm.recv = detail::load_csr(z, "part_comm_recv", nr, static_cast<std::int64_t>(m.n_cells));
        p.interface_ranks = z.get("part_interface_ranks").as<std::int64_t>();
        p.interface_offsets = z.get("part_interface_offsets").as<std::int64_t>();
        if (p.n_owned_cells > m.n_cells || p.n_inner_cells > p.n_owned_cells || p.n_inner_faces > m.n_internal_faces)
            fail("partition counts are inconsistent");
        if (p.cell_gid.size() != m.n_cells || p.node_gid.size() != m.n_nodes || p.face_gid.size() != m.n_faces ||
            p.halo_owner.size() != m.n_cells - p.n_owned_cells || p.halo_layer.size() != p.halo_owner.size())
            fail("partition arrays have the wrong size");
        if (p.interface_offsets.size() != p.interface_ranks.size() + 1) fail("interface ranges are inconsistent");
        for (std::size_t i = 0; i + 1 < p.interface_offsets.size(); ++i)
            if (p.interface_offsets[i] < 0 || p.interface_offsets[i] > p.interface_offsets[i + 1] ||
                static_cast<std::size_t>(p.interface_offsets[i + 1]) > m.n_internal_faces)
                fail("interface face ranges are out of range");
        m.partition = std::move(p);
    }
    return m;
}

}  // namespace fvm_mesh
