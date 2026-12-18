<!-- PR into dev. One PR = one gate (or one piece of infra). Branch: ws/<W#>-<topic> from dev. -->

## 무엇을 바꿨나

-

워크스트림: W?   ·   계획 문서: https://claude.ai/artifact/W2A4jPAXRvy6P4qxZBWS2P

## 바뀐 게이트

| 게이트 | 이전 | 이후 | 결과 파일 |
|---|---|---|---|
| G? | | | `bench/results/...json` |

게이트를 바꾸지 않으면 "없음"이라고 적기.

## CPU 테스트 (CI가 자동으로 돌림)

- [ ] `tests/test_convex_thread.py --engine cpu`
- [ ] `tests/test_flip.py`
- [ ] `python -m fad_sim.bench.gates --check`

## GPU 실행 요청 (컨테이너에 GPU 없음, 웅찬님이 실행)

```bash
# 환경: requirements-newton.txt (또는 MJWarp 경로는 requirements.txt -c constraints-cpu.txt + mujoco-warp)
# 명령:

# 기대값:
```

결과 JSON을 `bench/results/`에 붙이거나 이 PR에 댓글로 남겨 주세요.

## 체크

- [ ] `g1_utter/`를 고치지 않았다 (고쳤다면 이유와 `up/` PR 계획)
- [ ] 버전 고정(`requirements-newton.txt`, `constraints-cpu.txt`)을 바꿨다면 모든 게이트 재실행 결과를 붙였다
- [ ] G1/Sharpa 메시 같은 라이선스 자산을 넣지 않았다
- [ ] 결정이 있으면 `docs/decisions/NNN-*.md`를 추가했다
