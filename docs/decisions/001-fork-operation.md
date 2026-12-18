# 001. Work in a fork, integrate on dev

- Date: 2026-12-18
- Status: accepted
- Decided by: the user ("일단은 fork 해서 사용하자", 2026-12-18)

## Context

`MinchoU/g1_utter_assembly` validates UTTER thread seating on MuJoCo / MJWarp. We need to add a Newton (Isaac Lab 3) port, measurement, real2sim and asset generation, with several sessions working in parallel. We have no write access to the original and want to keep taking upstream changes.

## Decision

1. Work in the `wxxng/g1_utter_assembly` fork. `main` mirrors upstream (fast-forward only), integration happens on `dev`, and `dev` is the fork's default branch.
2. Our code lives in new packages `fad_sim/`, `real2sim/` and `bench/`. `g1_utter/` is imported, never edited, so upstream syncs rarely conflict.
3. One `ws/<W#>-<topic>` branch per session; one PR per gate. Only the user merges.
4. Upstream changes come in through `sync/upstream-<date>` merge PRs (no rebase). See `docs/upstream-sync.md`.
5. Fixes that help upstream go out as `up/<topic>` cherry-picks, after the user's OK.
6. Pass/fail is numeric: G0–G6 in `bench/gates.yaml`. CPU tests run in GitHub Actions; GPU gates are run as Slurm jobs (via `gpu-dispatch`) from a committed head, with results under `bench/results/`.
7. G1 / Sharpa meshes stay out of the repo (license) and come from `G1_SHARPA_DIR`.

## Consequences

- We can restructure our side freely while still taking upstream. Directory ownership (`docs/ownership.md`) keeps sessions from colliding.
- Fixing a `g1_utter/` bug needs an upstream round trip. When urgent, wrap it on the `fad_sim/` side and open the `up/` PR alongside.
- If we become collaborators upstream, work can move to the original repository.
