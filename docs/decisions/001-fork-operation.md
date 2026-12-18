# 001. fork로 운영하고 dev에 모은다

- 날짜: 2026-12-18
- 상태: 채택

## 배경

`MinchoU/g1_utter_assembly`는 MuJoCo / MJWarp로 UTTER 나사 체결을 검증한 레포예요. 우리는 여기에 Newton(Isaac Lab 3) 이전, 계측, real2sim, 자산 생성을 여러 세션이 병렬로 붙여야 해요. 원본에 쓰기 권한은 없고, upstream 변경은 계속 받아야 해요.

## 결정

1. `wxxng/g1_utter_assembly` fork에서 작업한다. `main`은 upstream 미러(fast-forward만), 통합은 `dev`, fork 기본 브랜치는 `dev`.
2. 우리 코드는 새 패키지 `fad_sim/`과 `real2sim/`, `bench/`에 둔다. `g1_utter/`는 고치지 않고 import만 한다. 그래서 upstream sync는 거의 충돌이 없다.
3. 세션마다 `ws/<W#>-<주제>` 브랜치, PR 하나는 게이트 하나 크기. 머지는 웅찬님만.
4. upstream 반영은 `sync/upstream-<날짜>` 브랜치에서 merge(rebase 안 함). 절차는 `docs/upstream-sync.md`.
5. upstream에도 쓸모 있는 수정은 `up/<주제>`로 cherry-pick해서 MinchoU에게 PR.
6. 판정은 숫자로: `bench/gates.yaml`의 G0–G6. CPU 테스트는 GitHub Actions, GPU 게이트는 세션이 명령과 기대값을 PR에 적고 웅찬님이 실행해 `bench/results/`에 결과를 붙인다.
7. G1/Sharpa 메시는 라이선스 때문에 레포에 넣지 않고 `G1_SHARPA_DIR`로 받는다.

## 결과

- 장점: upstream을 계속 받으면서 우리 쪽 구조를 자유롭게 바꿀 수 있다. 세션 간 파일 충돌이 디렉터리 소유(`docs/ownership.md`)로 줄어든다.
- 비용: `g1_utter/` 버그를 고치려면 upstream 왕복이 필요하다. 급하면 `fad_sim/` 쪽에서 감싸서 우회하고 `up/` PR을 같이 연다.
- 나중에 collaborator가 되면 원본에서 바로 작업하도록 옮길 수 있다.
