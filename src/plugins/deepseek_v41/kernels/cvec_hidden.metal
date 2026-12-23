// Q0 projection on a single collapsed hidden stream [L, D].
// One threadgroup per row; same f32 reduction/order as the validated HC-stream P0.
const uint row = threadgroup_position_in_grid.y;
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint D = uint(x_shape[1]);
const size_t base = size_t(row) * D;

float acc = 0.0f;
for (uint d = tid; d < D; d += TG) acc += float(x[base + d]) * dir[d];
acc = metal::simd_sum(acc);

threadgroup float partial[TG / 32];
if (lane == 0) partial[sg] = acc;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

float dotv = 0.0f;
for (uint g = 0; g < TG / 32; ++g) dotv += partial[g];
const float strength = scal[LI];
for (uint d = tid; d < D; d += TG)
    out[base + d] = T(float(x[base + d]) - strength * dotv * dir[d]);
