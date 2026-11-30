# Teacher target shaping: 대표 단어 지배 완화 — 사전 등록

2026-11-26 실행 전 등록. 브랜치 `exp/vocab-prototype-dino`. Optuna 탐색은 하지 않는다(파일명은 campaign 도구 규약).

## 동기

STS 오차 진단(브랜치 `exp/context-asymmetric-distillation`의 `docs/experiments/sts_error_analysis/RESULTS.md`)에서
C2는 SimCSE보다 teacher top-1 프로토타입이 같은 쌍을 과대평가하고(정답 Q1 +0.115), 다른 쌍의 패러프레이즈를 과소평가했다(Q5 −0.063).
STS가 대표 단어 하나에 지나치게 좌우된다. 원인 후보는 날카로운 teacher 분포(소수 단어에 확률 집중)와 의미 없는 허브 프로토타입이다.

실측 teacher 엔트로피(H_pt/ln K, confirm s101 학습 로그 구간 평균): **C2 0.034–0.050, C1 0.16–0.24**.

## 조건 (모두 config의 `loss` 키만 바꾼다. 키가 없으면 기존 run과 비트 단위로 같다)

| 이름 | 변경 |
|---|---|
| `ent{H*}` | `teacher_entropy_target` = H* ∈ {0.05, 0.1, 0.2, 0.4}, lr 0.05, EMA 0.9. τ_t 초기값 = `warmup_teacher_temp`, 범위 [0.01, 10]. warmup 램프와 late 완화 키 3개(`teacher_temp_late_*`)를 제거한다. teacher 동결 시점은 기준 그대로 둔다. |
| `mask` | `teacher_prototype_mask` = special, subword(`##`), punct(영숫자 없음), stopword(NLTK 179단어). 30,522 중 7,161 제외 → 23,361 허용 (special 999, subword 5,828, punct 367, stopword 150; 겹침 제외 전 개수). teacher target에서만 제외한다. |
| `sinkhorn` | `sinkhorn_iterations` 3, `sinkhorn_queue` 2048. 지난 teacher logit 큐 + 현재 배치에 log 공간 Sinkhorn-Knopp(DINOv2/SwAV). 큐가 찰 때까지(64 step) 기존 centering target. Sinkhorn target은 center를 빼지 않는다(center는 갱신만 한다). |

엔트로피 조절: `log τ ← clamp(log τ + η(H* − H_EMA))`, H는 문장별 target 엔트로피 평균 / ln K_eff. 배치 마지널 엔트로피는 centering이 맡는다.
온도 조절과 late 스케줄·Sinkhorn·개입(intervention)의 조합은 코드에서 거부한다.

## 기준과 설계

- 기준 config: `late_schedule_20261117` confirm **C1 t30**과 **C2 t35**의 seed 101 config(`configs/confirm_C{1,2}_*_s101.yaml`) 그대로.
- seed 101 한 개. 기존 confirm s101 run과 데이터 순서·초기화·노이즈가 같은 짝 비교다. 2 조건 × 6 변형 = 12 run, 각 4000 step.
- **재현 관문:** 본 run 전에 두 기준 config를 이 소스로 60 step 실행해, 원래 confirm s101 run의 `components.jsonl`·`evaluations.jsonl`
  공통 키가 모든 기록에서 같아야 한다. 다르면 중단한다.
- GPU: 공통 guard(계정 2개 한도, gs25009/gs25049 제외). 현재 C1 SentEval·MTEB 평가가 끝난 뒤 시작한다.

## 측정

- 주 지표: late dev(step 3500/3750/3999 STS-B dev 평균), 기준 s101 대비 차이.
- 보조: best dev, STS7 last(test, 평가는 학습 종료 후 1회), 후반(step ≥ 3000) `batch_KL`, `H_pt_norm`, `H_pt_norm_eff`, `teacher_temp`.
- 진단: last checkpoint로 STS 오차 진단(브랜치 `exp/context-asymmetric-distillation`의 `scripts/analyze_sts_errors.py`)의 "같은 대표 단어 과대평가 Δ"(정답 Q1–Q2, SimCSE 대비)를 다시 잰다.
- 해석 규칙: `batch_KL`이 기준보다 크게(절반 이하로) 무너지면 target이 너무 부드러운 것으로 보고 그 변형을 기각한다.
  1시드 선별 실험이므로 우열 판정은 하지 않고, late dev가 기준 이상이면서 Δ가 줄어든 변형만 3시드(101–103) 확인 후보로 올린다.
