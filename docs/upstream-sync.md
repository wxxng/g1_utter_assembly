# upstream 동기화

upstream: https://github.com/MinchoU/g1_utter_assembly (`main`). fork: https://github.com/wxxng/g1_utter_assembly.

## 브랜치

| 브랜치 | 역할 | 규칙 |
|---|---|---|
| `upstream/main` | MinchoU 원본 | 읽기만 |
| `origin/main` | upstream 미러 | fast-forward만. 직접 커밋 금지 |
| `origin/dev` | 통합 브랜치, fork 기본 브랜치 | PR로만 머지, 웅찬님 승인 |
| `ws/<W#>-<주제>` | 세션별 작업 | `dev`에서 따서 `dev`로 PR |
| `sync/upstream-<YYYYMMDD>` | upstream 반영 | `upstream/main`을 `dev`에 merge하는 PR |
| `up/<주제>` | MinchoU에게 보낼 것 | `upstream/main`에서 따서 cherry-pick |

## 처음 한 번

```bash
git remote add upstream https://github.com/MinchoU/g1_utter_assembly.git
git fetch upstream
```

## 주 1회 (또는 MinchoU가 push했을 때)

```bash
git fetch upstream origin

# 1) main을 upstream에 맞춤 (fast-forward만; 실패하면 누가 main에 커밋한 것이니 멈추고 확인)
git checkout main
git merge --ff-only upstream/main
git push origin main

# 2) dev로 들어갈 sync 브랜치 (rebase 하지 않음: dev 히스토리와 열린 ws/ 브랜치를 깨지 않게)
d=$(date +%Y%m%d)
git checkout -b sync/upstream-$d origin/dev
git merge --no-ff upstream/main -m "Sync upstream $(git rev-parse --short upstream/main)"
git push -u origin sync/upstream-$d
# -> GitHub에서 sync/upstream-$d -> dev PR. 템플릿의 "바뀐 게이트"에 upstream 변경 요약.
```

GitHub 웹의 "Sync fork" 버튼은 `main`만 맞추므로 1)을 대신할 수 있어요. 2)는 직접 해요.

## sync PR에서 확인할 것

- `g1_utter/`, `tests/`만 바뀌므로 보통 충돌이 없어요. 충돌이 나면 upstream 쪽을 우선하고, 우리 쪽 수정은 `up/` PR로 이미 보냈는지 확인해요.
- CPU CI(`cpu-tests`)가 통과해야 해요.
- 나사 파라미터(`utter_params.json`, `thread_convex.py`의 solref/조각 수, `asset.py` 치수)가 바뀌었으면 W1에 알려서 Newton 쪽 값도 바꾸고 G1–G3을 다시 돌려요. PR 본문에 그 사실을 적어요.
- `requirements.txt`가 바뀌면 `constraints-cpu.txt`, `requirements-newton.txt`와 맞는지 봐요.

## upstream에 보내기 (`up/`)

```bash
git checkout -b up/<주제> upstream/main
git cherry-pick <우리 커밋>      # g1_utter/ 버그 수정, 계측 등 MinchoU에게도 쓸모 있는 것만
git push -u origin up/<주제>
# -> MinchoU/g1_utter_assembly:main 으로 PR
```

첫 후보: mujoco 3.17 이상에서 `g1_utter/robot.py`의 weld equality `data`가 11개라 실패하는 문제 (`docs/decisions/002-version-pins.md`).
