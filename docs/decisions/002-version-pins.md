# 002. Newton 스택과 mujoco 버전 고정

- 날짜: 2026-12-18
- 상태: 채택

## 확인한 것 (2026-12-18, PyPI)

| 패키지 | 최신 | Isaac Lab 3.0.0이 고정한 값 |
|---|---|---|
| isaaclab | 3.0.0 (2026-10-19, Python 3.12 전용) | |
| newton | 1.9.0 (mujoco-warp ~4.1) | 1.6.1 (mujoco / mujoco-warp ~3.12) |
| warp-lang | 1.20.1 | 1.17.0 |
| mujoco, mujoco-warp | 4.2.0 | 3.12 (newton 1.6.1 경유) |
| torch | | 2.11.0 |
| rsl-rl-lib | 6.1.0 | 5.5.1 |

GitHub 태그도 `v3.0.0`이 최신 정식 릴리스예요.

`g1_utter/robot.py`의 `add_pair_welds`는 weld equality에 `data` 11개를 넘겨요. mujoco 3.17부터 12개를 요구해서 `ValueError: data should be a list/array of size 12`로 실패해요. 3.12, 3.13, 3.15, 3.16은 통과, 3.17, 4.0, 4.2는 실패를 직접 확인했어요. `requirements.txt`는 `mujoco>=3.3`이라 지금 새로 설치하면 4.2가 깔리고 테스트가 바로 깨져요.

mujoco 3.12에서 CPU 테스트 결과: `test_convex_thread.py --engine cpu` 통과(8 s), `test_flip.py` 통과(41 s, 최소 깊이 21.39 mm / seat 22.0 mm, 최대 풀림 0.93°).

## 결정

- `requirements-newton.txt`는 Isaac Lab 3.0.0이 PyPI에 고정한 값을 그대로 따른다: isaaclab 3.0.0, newton[sim] 1.6.1, warp-lang 1.17.0, mujoco / mujoco-warp 3.12.0, torch 2.11.0, rsl-rl-lib 5.5.1.
- CPU CI는 `requirements.txt -c constraints-cpu.txt`로 mujoco 3.12.0을 고정한다. MJWarp 기준값(G2 등)과 Newton 쪽이 같은 MuJoCo 버전을 쓰게 된다.
- newton 1.9 / mujoco 4.x로 올리려면 먼저 weld `data` 길이 문제를 `up/` PR로 upstream에 고쳐야 한다. 올릴 때는 PR 하나에서 모든 게이트를 다시 돌린다.

## 열린 것

- 기존 README 수치(105k physics steps/s 등)가 어느 mujoco-warp 버전에서 나왔는지 모른다. G2/G6 기준을 다시 잴 때 버전을 결과 JSON에 같이 남긴다.
