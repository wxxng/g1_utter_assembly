# 디렉터리 소유

각 경로는 한 워크스트림만 고쳐요. 다른 워크스트림의 경로를 바꿔야 하면 그 워크스트림 PR에 맡기거나 PR 본문에 이유를 적어요. 머지 승인은 모두 웅찬님(`@wxxng`, `.github/CODEOWNERS`).

| 경로 | 소유 | 비고 |
|---|---|---|
| `g1_utter/`, 기존 `tests/`, `scripts/`, `assets/`, `requirements.txt` | upstream (MinchoU) | 버그 수정만. 고치면 `up/<주제>` PR로 upstream에 돌려보냄 |
| `fad_sim/assets/`, `fad_sim/thread/` | W1 Newton 이전 | Newton ModelBuilder 자산과 나사 |
| `fad_sim/scene/`, `fad_sim/tasks/` | W2 G1 + Sharpa scene | Isaac Lab 3 task 등록 |
| `fad_sim/bench/`, `bench/gates.yaml`, `bench/results/` | W3 계측과 게이트 | 다른 워크스트림은 `gates.yaml`에 자기 게이트 항목만 추가/수정 |
| `real2sim/` | W4 실측과 보정 | 측정 절차, 원자료 CSV, 보정 스크립트 |
| `fad_sim/gen/` | W5 자산 생성과 검증 | 변형 샘플러, 자동 체크 |
| `.github/`, `requirements-newton.txt`, `constraints-cpu.txt`, `docs/` | W0 인프라 (공용) | 결정 기록은 `docs/decisions/NNN-제목.md` |

`fad_sim/bench/gates.py`는 `gates.yaml` 형식 검사와 판정만 해요. 게이트를 실제로 돌리는 러너는 W3이 같은 폴더에 만들어요.
