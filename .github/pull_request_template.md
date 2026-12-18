<!-- Target: dev. One PR = one gate or one piece of infra. Branch: ws/<W#>-<topic> from dev.
     Title: imperative, sentence case, <= 72 chars, scope prefix, e.g. "W1: Add convex thread contact gate".
     Open as draft until CPU CI passes. -->

## Summary

<!-- 1-3 sentences: what changed and why. Link the plan section or docs/decisions/NNN-*.md if this carries a decision. -->

## Changes

-

## Gates affected

| Gate | Before | After | Result file |
|---|---|---|---|
| G? | | | `bench/results/...json` |

<!-- Write "None" if no gate changes. -->

## Testing

CPU (CI runs these on every PR):

- [ ] `python tests/test_convex_thread.py --engine cpu`
- [ ] `python tests/test_flip.py`
- [ ] `python -m fad_sim.bench.gates --check`

GPU (the dev container has no GPU). Run as a Slurm job via `gpu-dispatch` from this PR's head commit, never on a
login node; the run dir gets `code_commit.txt` and `code.diff`.

```bash
# job kind and target (e.g. short check <= 1 h -> Yonsei 24 GB, --qos=base_qos --account=ys_ms):
# environment:
# command:
# expected (fixed before the run):
```

## Results

<!-- Every number with its source: run id or path, commit, date. Label estimates (one seed = estimate). Rates with denominators. -->

## Notes and risks

- `g1_utter/` changes: none <!-- or: reason + matching up/ PR -->
- Version pins (`requirements-newton.txt`, `constraints-cpu.txt`): unchanged <!-- if changed: all gates re-run -->
- Licensed assets (G1 / Sharpa meshes): none committed
- Decision docs:
