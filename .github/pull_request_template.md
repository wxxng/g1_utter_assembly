<!-- PRs target `dev`. Keep one PR = one gate (or one piece of infra).
     Branch: ws/<W#>-<topic> from dev. Title: Conventional Commits, e.g. "feat(thread): port convex threads to Newton". -->

## Summary

<!-- What changed and why, 1-3 sentences. Link the issue or plan section. -->

Workstream: W?

## Changes

-

## Gates affected

| Gate | Before | After | Results file |
|---|---|---|---|
| G? | | | `bench/results/...json` |

<!-- Write "None" if no gate changes. -->

## Testing

CPU (run by CI):

- [ ] `python tests/test_convex_thread.py --engine cpu`
- [ ] `python tests/test_flip.py`
- [ ] `python -m fad_sim.bench.gates --check`

GPU (the dev container has no GPU; the maintainer runs these as a Slurm job via the `gpu-dispatch` skill,
never on a login node, from the PR's head commit):

```bash
# job kind / suggested target (e.g. short check <= 1 h -> Yonsei 24 GB):
# environment:
# command:
# expected (written before the run, not changed after):
```

Attach the result JSON under `bench/results/` (with `code_commit`, job id and date) or as a PR comment.

## Checklist

- [ ] No changes to `g1_utter/` (if changed: reason and the matching `up/` PR)
- [ ] If a version pin changed (`requirements-newton.txt`, `constraints-cpu.txt`), all gates were re-run
- [ ] No licensed assets (G1 / Sharpa meshes) committed
- [ ] Decision record added under `docs/decisions/` if a design decision was made
