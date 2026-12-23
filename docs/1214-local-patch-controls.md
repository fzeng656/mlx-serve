# Isolated 1214 performance patch controls

Staging only. The existing service is not changed. For a real A/B, use
`MLX_SERVE_DSV41_ENGRAM_DIRECT_THREADS=0` to retain the previous production
budgets: 128 workers for a direct whole grid, 64 for a direct span. The
upstream #1658 default is 20 for both when the variable is unset. A value
from 1 to 128 sets both caps to that value. Buffered and dedicated
decode-LRU worker budgets do not change. The existing streamed whole-grid
dedup logic remains, alongside the new resident pressure behavior.

Set `MLX_SERVE_DSV41_IDX_NAX=0` for the old index scorer (non-NAX and
unsupported inputs also fall back automatically). Leave DSpark OFF for a
production candidate, with `MLX_SERVE_DSV4_DSPARK=0` and the existing
`--no-mtp --no-drafter` launch options, until real 1214 revalidation.

The static `test-build` cases are selected with
`-Dtest-filter=1214-backport-suite`.
