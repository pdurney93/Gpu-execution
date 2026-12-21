// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Thin CPU ABI around the Apache-2.0 Warp native geometry operations.
#include "builtin.h"

#include <cstdint>
#include <new>

extern "C" {

void warp_mesh_eval_position(uint64_t id, int face, float u, float v, float* out) {
    const wp::vec3 p = wp::mesh_eval_position(id, face, u, v);
    for (int i = 0; i < 3; ++i)
        out[i] = p[i];
}

void warp_mesh_query_point(uint64_t id, const float* p, float max_dist, float* out) {
    const wp::mesh_query_point_t q =
        wp::mesh_query_point_sign_normal(id, wp::vec3(p[0], p[1], p[2]), max_dist);
    out[0] = q.result ? 1.0f : 0.0f;
    out[1] = q.sign;
    out[2] = static_cast<float>(q.face);
    out[3] = q.u;
    out[4] = q.v;
}

void warp_mesh_query_ray(uint64_t id, const float* origin, const float* direction, float max_t, float* out) {
    const wp::mesh_query_ray_t q = wp::mesh_query_ray(
        id, wp::vec3(origin[0], origin[1], origin[2]), wp::vec3(direction[0], direction[1], direction[2]), max_t, -1);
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

uintptr_t warp_mesh_query_aabb_new(uint64_t id, const float* lower, const float* upper) {
    auto* state = new (std::nothrow) WarpMeshAabbQuery{
        wp::mesh_query_aabb(id, wp::vec3(lower[0], lower[1], lower[2]),
                            wp::vec3(upper[0], upper[1], upper[2]))};
    return reinterpret_cast<uintptr_t>(state);
}

int warp_mesh_query_aabb_next(uintptr_t handle) {
    auto* state = reinterpret_cast<WarpMeshAabbQuery*>(handle);
    if (!state)
        return -1;
    int face = -1;
    return wp::mesh_query_next_dynamic(state->query, face) ? face : -1;
}

void warp_mesh_query_aabb_free(uintptr_t handle) {
    delete reinterpret_cast<WarpMeshAabbQuery*>(handle);
}

int warp_hash_grid_point_id(uint64_t id, int sorted_index) {
    return wp::hash_grid_point_id(id, sorted_index);
}

struct WarpGridQuery {
    wp::hash_grid_query_f query;
};

uintptr_t warp_hash_grid_query_new(uint64_t id, const float* p, float radius) {
    auto* state = new (std::nothrow) WarpGridQuery{
        wp::hash_grid_query(id, wp::vec3(p[0], p[1], p[2]), radius)};
    return reinterpret_cast<uintptr_t>(state);
}

int warp_hash_grid_query_next(uintptr_t handle) {
    auto* state = reinterpret_cast<WarpGridQuery*>(handle);
    if (!state)
        return -1;
    return wp::hash_grid_query_next(state->query, state->query.current) ? state->query.current : -1;
}

void warp_hash_grid_query_free(uintptr_t handle) {
    delete reinterpret_cast<WarpGridQuery*>(handle);
}

void warp_volume_world_to_index(uint64_t id, const float* p, float* out) {
    const wp::vec3 q = wp::volume_world_to_index(id, wp::vec3(p[0], p[1], p[2]));
    for (int i = 0; i < 3; ++i)
        out[i] = q[i];
}

float warp_volume_sample_grad_f(uint64_t id, const float* p, int mode, float* grad) {
    wp::vec3 g;
    const float value = wp::volume_sample_grad_f(id, wp::vec3(p[0], p[1], p[2]), mode, g);
    for (int i = 0; i < 3; ++i)
        grad[i] = g[i];
    return value;
}

int warp_intersect_tri_tri(const float* a, const float* b) {
    wp::vec3 a0(a[0], a[1], a[2]), a1(a[3], a[4], a[5]), a2(a[6], a[7], a[8]);
    wp::vec3 b0(b[0], b[1], b[2]), b1(b[3], b[4], b[5]), b2(b[6], b[7], b[8]);
    return wp::intersect_tri_tri(a0, a1, a2, b0, b1, b2);
}

}
