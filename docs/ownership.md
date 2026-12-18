# Directory ownership

Each path is changed by one workstream only. If another workstream's path needs a change, ask that workstream or state the reason in the PR body. All merges are approved by `@wxxng` (`.github/CODEOWNERS`).

| Path | Owner | Notes |
|---|---|---|
| `g1_utter/`, existing `tests/`, `scripts/`, `assets/`, `requirements.txt` | upstream (MinchoU) | Not changed in the fork. Fixes go upstream as `up/<topic>` PRs after the user's OK |
| `fad_sim/assets/`, `fad_sim/thread/` | W1 Newton port | Newton ModelBuilder assets and threads |
| `fad_sim/scene/`, `fad_sim/tasks/` | W2 G1 + Sharpa scene | Isaac Lab 3 task registration |
| `fad_sim/bench/`, `bench/gates.yaml`, `bench/results/` | W3 measurement and gates | Other workstreams only add or edit their own entries in `gates.yaml` |
| `real2sim/` | W4 real2sim | Measurement protocol, raw CSV data, fitting scripts |
| `fad_sim/gen/` | W5 asset generation | Variant samplers, automatic checks |
| `.github/`, `requirements-newton.txt`, `constraints-cpu.txt`, `docs/` | W0 infra (shared) | Decision records go in `docs/decisions/NNN-title.md` |

`fad_sim/bench/gates.py` only validates `gates.yaml` and judges a results JSON. The runner that executes the gates is W3's, in the same folder.
