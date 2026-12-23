// Runtime rank-2 orthogonal projection on a collapsed hidden stream [L, D].
// q is [D, 2], scal is [n_layers, 2] where KIND 0=attention, 1=FFN.
const uint row = threadgroup_position_in_grid.y;
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint D = uint(x_shape[1]);
const size_t base = size_t(row) * D;

float a0 = 0.0f;
float a1 = 0.0f;
for (uint d = tid; d < D; d += TG) {
    const float xv = float(x[base + d]);
    a0 += xv * q[2 * d];
    a1 += xv * q[2 * d + 1];
}
a0 = metal::simd_sum(a0);
a1 = metal::simd_sum(a1);

threadgroup float p0[TG / 32];
threadgroup float p1[TG / 32];
if (lane == 0) {
    p0[sg] = a0;
    p1[sg] = a1;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

float d0 = 0.0f;
float d1 = 0.0f;
for (uint g = 0; g < TG / 32; ++g) {
    d0 += p0[g];
    d1 += p1[g];
}
const float strength = scal[2 * LI + KIND];
for (uint d = tid; d < D; d += TG) {
    const float proj = q[2 * d] * d0 + q[2 * d + 1] * d1;
    out[base + d] = T(float(x[base + d]) - strength * proj);
}
