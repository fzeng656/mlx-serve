// Per-point local refusal direction projection on hidden stream [L,D].
// dirs is [n_layers, 2, D], KIND 0=attention and 1=FFN.
const uint row = threadgroup_position_in_grid.y;
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint D = uint(x_shape[1]);
const size_t base = size_t(row) * D;
const size_t db = size_t(2 * LI + KIND) * D;

float acc = 0.0f;
for (uint d = tid; d < D; d += TG)
    acc += float(x[base + d]) * dirs[db + d];
acc = metal::simd_sum(acc);

threadgroup float partial[TG / 32];
if (lane == 0) partial[sg] = acc;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

float dotv = 0.0f;
for (uint g = 0; g < TG / 32; ++g) dotv += partial[g];
const float strength = scal[2 * LI + KIND];
for (uint d = tid; d < D; d += TG)
    out[base + d] = T(float(x[base + d]) - strength * dotv * dirs[db + d]);
