# Upstream sync

Upstream: https://github.com/MinchoU/g1_utter_assembly (`main`). Fork: https://github.com/wxxng/g1_utter_assembly.

## Branches

| Branch | Role | Rule |
|---|---|---|
| `upstream/main` | MinchoU's original | read only |
| `origin/main` | upstream mirror | fast-forward only, no direct commits |
| `origin/dev` | integration branch, fork default | merged through PRs only, approved by the user |
| `ws/<W#>-<topic>` | per-session work | branch from `dev`, PR into `dev` |
| `sync/upstream-<YYYYMMDD>` | upstream intake | PR that merges `upstream/main` into `dev` |
| `up/<topic>` | changes offered to MinchoU | branch from `upstream/main`, cherry-pick, PR upstream after the user's OK |

## Once

```bash
git remote add upstream https://github.com/MinchoU/g1_utter_assembly.git
git fetch upstream
```

## Weekly, or when MinchoU pushes

```bash
git fetch upstream origin

# 1) Fast-forward main to upstream. If this fails, someone committed to main: stop and check.
git checkout main
git merge --ff-only upstream/main
git push origin main

# 2) Sync branch into dev. Merge, do not rebase: keeps dev history and open ws/ branches intact.
d=$(date +%Y%m%d)
git checkout -b sync/upstream-$d origin/dev
git merge --no-ff upstream/main -m "Sync: Merge upstream $(git rev-parse --short upstream/main)"
git push -u origin sync/upstream-$d
# -> open a PR sync/upstream-$d -> dev; summarise the upstream changes in "Changes".
```

GitHub's "Sync fork" button only updates `main`, so it can replace step 1. Step 2 is always manual.

## What to check in a sync PR

- Only `g1_utter/` and `tests/` change upstream, so conflicts are rare. On a conflict, prefer upstream and check whether our side already went out as an `up/` PR.
- CPU CI (`cpu-tests`) must pass.
- If thread parameters change (`utter_params.json`, solref or piece count in `thread_convex.py`, dimensions in `asset.py`), tell W1 so the Newton side follows and G1–G3 are re-run. Say so in the PR body.
- If `requirements.txt` changes, check it against `constraints-cpu.txt` and `requirements-newton.txt`.

## Sending changes upstream (`up/`)

```bash
git checkout -b up/<topic> upstream/main
git cherry-pick <our commit>     # only g1_utter/ bug fixes or tools useful to MinchoU
git push -u origin up/<topic>
# -> PR into MinchoU/g1_utter_assembly:main, only after the user's OK
```

First candidate: weld equality `data` in `g1_utter/robot.py` has 11 values and fails on mujoco >= 3.17 (`docs/decisions/002-version-pins.md`).
