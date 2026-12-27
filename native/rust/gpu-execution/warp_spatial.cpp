// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Thin CPU ABI around the Apache-2.0 Warp native geometry operations.
#define PNANOVDB_BUF_BOUNDS_CHECK
#include "builtin.h"

#include <cstdint>
#include <new>

extern "C" {

static void warp_mesh_eval_position(uint64_t id, int face, float u, float v, float* out) {
    const wp::vec3 p = wp::mesh_eval_position(id, face, u, v);
    for (int i = 0; i < 3; ++i)
        out[i] = p[i];
}

static void warp_mesh_query_point(uint64_t id, const float* p, float max_dist, float* out) {
    const wp::mesh_query_point_t q =
        wp::mesh_query_point_sign_normal(id, wp::vec3(p[0], p[1], p[2]), max_dist);
    if (!q.result) { for (int i = 0; i < 5; ++i) out[i] = 0.f; return; }
    out[0] = q.result ? 1.0f : 0.0f;
    out[1] = q.sign;
    out[2] = static_cast<float>(q.face);
    out[3] = q.u;
    out[4] = q.v;
}

static void warp_mesh_query_ray(uint64_t id, const float* origin, const float* direction, float max_t, float* out) {
    const wp::mesh_query_ray_t q = wp::mesh_query_ray(
        id, wp::vec3(origin[0], origin[1], origin[2]), wp::vec3(direction[0], direction[1], direction[2]), max_t, -1);
    if (!q.result) { for (int i = 0; i < 9; ++i) out[i] = 0.f; return; }
    out[0] = q.result ? 1.0f : 0.0f;
    out[1] = q.sign;
    out[2] = static_cast<float>(q.face);
    out[3] = q.t;
    out[4] = q.u;
    out[5] = q.v;
    for (int i = 0; i < 3; ++i)
        out[6 + i] = q.normal[i];
}

struct WarpMeshAabbQuery {
    wp::mesh_query_aabb_t query;
};

static uintptr_t warp_mesh_query_aabb_new(uint64_t id, const float* lower, const float* upper) {
    auto* state = new (std::nothrow) WarpMeshAabbQuery{
        wp::mesh_query_aabb(id, wp::vec3(lower[0], lower[1], lower[2]),
                            wp::vec3(upper[0], upper[1], upper[2]))};
    return reinterpret_cast<uintptr_t>(state);
}

static int warp_mesh_query_aabb_next(uintptr_t handle) {
    auto* state = reinterpret_cast<WarpMeshAabbQuery*>(handle);
    if (!state)
        return -1;
    int face = -1;
    return wp::mesh_query_next_dynamic(state->query, face) ? face : -1;
}

static void warp_mesh_query_aabb_free(uintptr_t handle) {
    delete reinterpret_cast<WarpMeshAabbQuery*>(handle);
}

static int warp_hash_grid_point_id(uint64_t id, int sorted_index) {
    return wp::hash_grid_point_id(id, sorted_index);
}

struct WarpGridQuery {
    wp::hash_grid_query_f query;
};

static uintptr_t warp_hash_grid_query_new(uint64_t id, const float* p, float radius) {
    auto* state = new (std::nothrow) WarpGridQuery{
        wp::hash_grid_query(id, wp::vec3(p[0], p[1], p[2]), radius)};
    return reinterpret_cast<uintptr_t>(state);
}

static int warp_hash_grid_query_next(uintptr_t handle) {
    auto* state = reinterpret_cast<WarpGridQuery*>(handle);
    if (!state)
        return -1;
    return wp::hash_grid_query_next(state->query, state->query.current) ? state->query.current : -1;
}

static void warp_hash_grid_query_free(uintptr_t handle) {
    delete reinterpret_cast<WarpGridQuery*>(handle);
}

static void warp_volume_world_to_index(uint64_t id, const float* p, float* out) {
    const wp::vec3 q = wp::volume_world_to_index(id, wp::vec3(p[0], p[1], p[2]));
    for (int i = 0; i < 3; ++i)
        out[i] = q[i];
}

static float warp_volume_sample_grad_f(uint64_t id, const float* p, int mode, float* grad) {
    wp::vec3 g;
    const float value = wp::volume_sample_grad_f(id, wp::vec3(p[0], p[1], p[2]), mode, g);
    for (int i = 0; i < 3; ++i)
        grad[i] = g[i];
    return value;
}

static int warp_intersect_tri_tri(const float* a, const float* b) {
    wp::vec3 a0(a[0], a[1], a[2]), a1(a[3], a[4], a[5]), a2(a[6], a[7], a[8]);
    wp::vec3 b0(b[0], b[1], b[2]), b1(b[3], b[4], b[5]), b2(b[6], b[7], b[8]);
    return wp::intersect_tri_tri(a0, a1, a2, b0, b1, b2);
}

}

// The interpreter sees exact, non-recycled integer tokens. Native pointers
// stay inside this translation unit. A query retains its source allocation.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <numeric>
#include <unordered_map>
#include <deque>
#include <vector>

namespace {
struct Resource {
    std::vector<uint64_t> volume;
    pnanovdb_buf_t buffer() {
        return pnanovdb_make_buf(reinterpret_cast<uint32_t*>(volume.data()), volume.size()*2);
    }
    wp::HashGrid grid{};
    wp::Mesh mesh{};
    std::vector<int> ids, starts, ends, cells, indices;
    std::vector<wp::vec3> points, lo, hi;
    std::vector<wp::BVHPackedNodeHalf> lower, upper;
    int root = 0;
    bool is_grid = false;

    int node(int first, int last, int depth) {
        auto& tree = mesh.bvh;
        int i = tree.num_nodes++;
        tree.max_depth = std::max(tree.max_depth, depth);
        wp::bounds3 bounds;
        for (int j = first; j < last; ++j)
            bounds.add_bounds(lo[ids[j]], hi[ids[j]]);
        if (last - first <= 4) {
            lower[i] = wp::make_node(bounds.lower, first, true);
            upper[i] = wp::make_node(bounds.upper, last, false);
            ++tree.num_leaf_nodes;
        } else {
            auto extent = bounds.edges();
            int axis = extent[1] > extent[0] ? 1 : 0;
            if (extent[2] > extent[axis]) axis = 2;
            int mid = first + (last - first) / 2;
            std::nth_element(ids.begin()+first, ids.begin()+mid, ids.begin()+last,
                [&](int a, int b) {
                    return double(lo[a][axis]) + hi[a][axis] < double(lo[b][axis]) + hi[b][axis];
                });
            int left = node(first, mid, depth+1);
            int right = node(mid, last, depth+1);
            lower[i] = wp::make_node(bounds.lower, left, false);
            upper[i] = wp::make_node(bounds.upper, right, false);
        }
        return i;
    }
};
struct Cursor {
    std::shared_ptr<Resource> owner;
    uintptr_t native = 0;
    ~Cursor() {
        if (owner && native) {
            if (owner->is_grid) warp_hash_grid_query_free(native);
            else warp_mesh_query_aabb_free(native);
        }
    }
};
using Cursors = std::unordered_map<uint64_t, std::unique_ptr<Cursor>>;
thread_local std::unordered_map<uint64_t, std::shared_ptr<Resource>> resources;
// Growing the scope stack must not copy maps of move-only cursors on MSVC.
thread_local std::deque<Cursors> scopes;
std::atomic<uint64_t> sequence{1};
uint64_t token() {
    auto id = sequence.fetch_add(1);
    return id <= 9007199254740991ULL ? id : 0;
}
bool valid_cell(float x) {
    return std::isfinite(x) && x > -1048576.f && x < 1073741824.f;
}
}
// Use bounded PNanoVDB reads even at the final value address. The default
// accessor dereferences a raw pointer and assumes a trusted grid.
struct FloatGrid {
    using ValueType = float;
    pnanovdb_buf_t buf;
    bool valid = true;
    bool is_valid() const { return valid; }
    void init_cache() {}
    float read_single(pnanovdb_coord_t coord) {
        auto address = pnanovdb_root_get_value_address(PNANOVDB_GRID_TYPE_FLOAT, buf,
            wp::volume::get_root(buf), &coord);
        if (address.byte_offset / 4 >= buf.size_in_words) valid = false;
        return pnanovdb_read_float(buf, address);
    }
    float read_cache(pnanovdb_coord_t coord) { return read_single(coord); }
};

extern "C" uint64_t gx_volume(const uint8_t* data, size_t length) noexcept try {
    if (length < 832 || length % 32 || length > (1u << 28)) return 0;
    auto r = std::make_shared<Resource>();
    r->volume.resize(length/8);
    memcpy(r->volume.data(), data, length);
    auto buf = r->buffer();
    auto root = wp::volume::get_root(buf);
    if ((r->volume[0] != 0x304244566f6e614eULL && r->volume[0] != 0x314244566f6e614eULL)
        || wp::volume::get_grid_type(buf) != PNANOVDB_GRID_TYPE_FLOAT
        || pnanovdb_grid_get_grid_size(buf, wp::volume::get_grid(buf)) != length
        || root.address.byte_offset > length-64
        || pnanovdb_root_get_tile_count(buf, root) > (length-root.address.byte_offset-64)/32)
        return 0;
    auto id = token();
    if (id) resources.emplace(id, std::move(r));
    return id;
} catch (...) { return 0; }

extern "C" uint64_t gx_grid(const int* dims, const float* points, int n, float width) noexcept try {
    if (!(width > 0) || !std::isfinite(width) || !std::isfinite(1.f/width) || n < 0) return 0;
    int count = 1;
    for (int i = 0; i < 3; ++i) {
        if (dims[i] <= 0 || dims[i] > (1<<30)/count) return 0;
        count *= dims[i];
    }
    auto r = std::make_shared<Resource>();
    r->is_grid = true;
    auto& g = r->grid;
    g.dim_x = dims[0]; g.dim_y = dims[1]; g.dim_z = dims[2];
    g.cell_width = width; g.cell_width_inv = 1.f/width;
    g.num_points = g.max_points = n;
    r->starts.resize(count); r->ends.resize(count);
    r->cells.resize(n); r->ids.resize(n);
    for (int i = 0; i < n; ++i) {
        const float* p = points + size_t(i)*3;
        for (int j=0; j<3; ++j)
            if (!valid_cell(std::floor(p[j]*g.cell_width_inv))) return 0;
        r->cells[i] = wp::hash_grid_index(g, wp::vec3(p[0],p[1],p[2]));
        ++r->ends[r->cells[i]];
    }
    std::partial_sum(r->ends.begin(), r->ends.end(), r->ends.begin());
    r->starts = r->ends;
    for (int i = n; i > 0; --i) r->ids[--r->starts[r->cells[i-1]]] = i-1;
    g.point_cells = r->cells.data(); g.point_ids = r->ids.data();
    g.cell_starts = r->starts.data(); g.cell_ends = r->ends.data();
    auto id = token();
    if (id) resources.emplace(id, r);
    return id;
} catch (...) { return 0; }

extern "C" uint64_t gx_mesh(const float* points, int n, const int* indices, int faces) noexcept try {
    if (n <= 0 || faces <= 0 || faces > (1<<24)) return 0;
    auto r = std::make_shared<Resource>();
    for (int i=0; i<n; ++i) {
        const float* p = points + size_t(i)*3;
        for (int j=0; j<3; ++j) if (!std::isfinite(p[j])) return 0;
        r->points.emplace_back(p[0],p[1],p[2]);
    }
    r->indices.assign(indices, indices+3*faces);
    for (int v : r->indices) if (v < 0 || v >= n) return 0;
    double perimeter = 0;
    for (int i=0; i<faces; ++i) {
        wp::bounds3 bounds;
        for (int j=0; j<3; ++j) {
            auto p = r->points[indices[3*i+j]];
            bounds.add_point(p);
            perimeter += wp::length(p-r->points[indices[3*i+(j+1)%3]]);
        }
        r->lo.push_back(bounds.lower); r->hi.push_back(bounds.upper);
    }
    auto& m = r->mesh;
    m.points = wp::array_t<wp::vec3>(r->points.data(), n);
    m.indices = wp::array_t<int>(r->indices.data(), faces*3);
    m.num_tris = faces; m.num_points = n; m.average_edge_length = float(perimeter/(3*faces));
    r->ids.resize(faces); std::iota(r->ids.begin(), r->ids.end(), 0);
    r->lower.resize(2*faces); r->upper.resize(2*faces);
    auto& tree = m.bvh;
    tree.root = &r->root; tree.primitive_indices = r->ids.data();
    tree.item_lowers = m.lowers = r->lo.data(); tree.item_uppers = m.uppers = r->hi.data();
    tree.node_lowers = r->lower.data(); tree.node_uppers = r->upper.data();
    tree.num_items = faces; tree.max_nodes = 2*faces; tree.leaf_size = 4;
    r->root = r->node(0, faces, 0);
    auto id = token();
    if (id) resources.emplace(id, r);
    return id;
} catch (...) { return 0; }

extern "C" void gx_release(uint64_t id) noexcept { resources.erase(id); }
extern "C" bool gx_enter() noexcept try { scopes.emplace_back(); return true; } catch (...) { return false; }
extern "C" void gx_leave() noexcept { if (!scopes.empty()) scopes.pop_back(); }

// Local ABI opcodes are independent of execution-ir discriminants.
extern "C" int gx_query(int op, uint64_t id, const float* p, double* out) noexcept try {
    if (scopes.empty()) return 8;
    auto& cursors = scopes.back();
    if (op == 3 || op == 7) {
        auto it = cursors.find(id);
        if (it == cursors.end() || it->second->owner->is_grid != (op == 3)) return 8;
        auto h = it->second->native;
        out[0] = op == 3 ? warp_hash_grid_query_next(h) : warp_mesh_query_aabb_next(h);
        return 0;
    }
    if (op == 8) { out[0] = warp_intersect_tri_tri(p, p+9); return 0; }
    auto it = resources.find(id);
    if (it == resources.end()) return 8;
    auto r = it->second;
    if (op == 9 || op == 10) {
        if (r->volume.empty()) return 8;
        for (int i=0; i<3; ++i)
            if (!std::isfinite(p[i]) || std::abs(p[i]) >= 2147483648.f) return 8;
        auto buf = r->buffer();
        if (op == 9) {
            pnanovdb_vec3_t world{p[0], p[1], p[2]};
            auto q = pnanovdb_grid_world_to_indexf(buf, wp::volume::get_grid(buf), &world);
            out[0]=q.x; out[1]=q.y; out[2]=q.z;
        } else {
            if (p[3] != 0 && p[3] != 1) return 8;
            FloatGrid accessor{buf};
            wp::vec3 grad;
            out[0] = wp::volume::volume_sample_grad(accessor, wp::vec3(p[0],p[1],p[2]), int(p[3]), grad);
            if (!accessor.valid) return 8;
            for (int i=0; i<3; ++i) out[i+1]=grad[i];
        }
        return 0;
    }
    if (!r->volume.empty() || r->is_grid != (op == 1 || op == 2)) return 8;
    auto grid = reinterpret_cast<uint64_t>(&r->grid);
    auto mesh = reinterpret_cast<uint64_t>(&r->mesh);
    if (op == 1) {
        if (!(p[0] >= 0 && double(p[0]) < r->grid.num_points)) return 8;
        out[0] = warp_hash_grid_point_id(grid, int(p[0]));
    } else if (op == 2 || op == 6) {
        auto cursor = std::make_unique<Cursor>();
        cursor->owner = r;
        if (op == 2) {
            if (!(p[3] >= 0)) return 8;
            for (int j=0; j<3; ++j)
                for (float delta : {-p[3], p[3]})
                    if (!valid_cell(std::floor((p[j]+delta)*r->grid.cell_width_inv))) return 8;
            cursor->native = warp_hash_grid_query_new(grid, p, p[3]);
        } else cursor->native = warp_mesh_query_aabb_new(mesh, p, p+3);
        auto key = token();
        if (!key || !cursor->native) return 8;
        cursors.emplace(key, std::move(cursor));
        out[0] = double(key);
    } else {
        float result[9]{};
        if (op == 0) {
            if (!(p[0] >= 0 && p[0] < r->mesh.num_tris)) return 8;
            warp_mesh_eval_position(mesh, int(p[0]), p[1], p[2], result);
        } else if (op == 4) warp_mesh_query_point(mesh, p, p[3], result);
        else if (op == 5) warp_mesh_query_ray(mesh, p, p+3, p[6], result);
        else return 7;
        std::copy(result, result + (op == 0 ? 3 : op == 4 ? 5 : 9), out);
    }
    return 0;
} catch (...) { return 8; }
