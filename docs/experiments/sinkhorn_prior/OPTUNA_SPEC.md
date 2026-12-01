# Sinkhorn-Knopp + 프로토타입 마스크 + 큐 + 열 사전분포 — 사전 등록

2026-12-01 실행 전 등록. 브랜치 `exp/vocab-prototype-dino`. Optuna 탐색은 하지 않는다(파일명은 campaign 도구 규약).

## 동기

[target shaping](../target_shaping/RESULTS.md)의 `sinkhorn` 변형(마스크 없음, 큐 2,048, 균등 열 목표)은 대표 단어 지배도를
SimCSE 수준(0.136 vs 0.13)으로 낮췄지만 STS7이 약 4점 떨어졌다. 문장당 약 15개 단어를 덮어야 했고(30,522 / 2,080),
의미 없는 프로토타입까지 균등하게 써야 해서 target이 지나치게 부드러웠다(H/lnK C2 0.34, C1 0.74; batch_KL 절반 수준).
이번 설계는 세 원인을 바로잡는다: 마스크로 쓰레기 프로토타입 제거, 큐 확대(문장당 약 5개 / 2.7개 단어), 열 목표를 균등 대신
코퍼스 빈도^α로 둔다.

## 구현 (모두 config 키. 키가 없으면 기존 run과 비트 단위로 같다)

- `teacher_prototype_mask`: special, subword(`##`), punct, stopword, **number**(숫자를 포함한 토큰). 30,522 중 8,164 제외 → **22,358** 허용.
- `sinkhorn_iterations` 3, `sinkhorn_queue` N: 지난 teacher logit FIFO 큐 + 현재 배치에 log 공간 SK, 현재 배치 행만 target.
  큐가 찰 때까지(N/32 step) 기존 centering target. SK target은 center를 빼지 않는다(center는 갱신만 한다). 학생 쪽은 그대로.
- `sinkhorn_prior_alpha` α, `sinkhorn_prior_counts_path`: 열 목표 ∝ (코퍼스 토큰 빈도 + 1)^α, 허용 열에서 정규화.
  빈도는 학습 코퍼스 `data/sentences.jsonl`(985,723문장, 특수 토큰 제외)에서 campaign당 1회 계산해 캐시한다.
  teacher 마지널 EMA는 허브 쏠림을 그대로 담고 있어 쓰지 않는다. 키가 없으면 열 목표는 균등(기존 계산식 그대로).
- `hub_window` 2048: 최근 2,048개 문장의 target top-1 단어 중 가장 흔한 20개가 차지하는 비율(`hub_top20_share`)과 서로 다른 top-1 수.
  진단 전용이며 target 계산을 바꾸지 않는다. 모든 조건에 켠다.
- 큐는 전체 어휘 fp32(8,192 × 30,522 ≈ 1 GB)이고 SK는 float64다. 지난 `sinkhorn` 변형의 계산식을 그대로 보존하기 위해서다.

## 조건 (C1 t30, C2 t35 기준 × seed 101–103, 각 4000 step)

| 이름 | 변경 |
|---|---|
| `base` | 없음(허브 지표만). 재현 확인용 재실행 |
| `mask` | 마스크만 |
| `sk_uniform_4096` | 마스크 + SK 균등, N 4,096 |
| `sk_prior_4096` | 마스크 + SK 사전분포 α 0.5, N 4,096 |
| `sk_prior_8192` | 마스크 + SK 사전분포 α 0.5, N 8,192 |
| `sk_prior_4096_off` | `sk_prior_4096` + 후반 안정화 끔(sharpening 완화 키 3개와 `teacher_freeze_frac` 제거) |

teacher 온도는 기준 스케줄 그대로다(C1 후반 약 1.48, C2 약 0.45). C1은 온도가 높아 SK target이 더 부드러울 수 있다.
엔트로피 목표 온도 조절은 켜지 않는다(SK와 역할이 겹친다).

2 기준 × 6 조건 × 3 seed = 36 run. seed 101을 모든 조건에서 먼저 실행한다. GPU는 공통 guard(계정 2개 한도, 유휴 GPU ≥4개면 초과 허용,
gs25009/gs25049 제외)로 2 slot.

## 재현 관문

1. 본 run 전에 C1·C2 seed 101 기준 config를 이 소스로 60 step 실행해 원래 confirm run 기록의 공통 키가 모두 같아야 한다. 다르면 중단한다.
2. `base` 6개 run은 원래 confirm run과 4,000 step 전체 기록을 비교해 `reproduction.json`에 남긴다.

## 측정

- 주 지표: late dev(step 3500/3750/3999 STS-B dev 평균), 3시드 평균의 base 대비 차이.
- 보조: STS7 last(test, 학습 후 1회), 후반(step ≥ 3000) `batch_KL`, `H_pt_norm_eff`, `hub_top20_share`, `teacher_temp`.
- 진단: last checkpoint로 "같은 대표 단어 과대평가 Δ"(브랜치 `exp/context-asymmetric-distillation`의 `scripts/analyze_sts_errors.py`, C2 s101 teacher 분할 고정).
- MTEB 군집화·쌍 분류(정규화): 각 조건 seed 101.
- 해석 규칙(사전 고정):
  - 후반 `batch_KL`이 같은 기준 base의 절반 이하면 target이 너무 부드러운 것으로 보고 그 조건을 기각한다.
  - 3시드 late dev 평균이 base 이상이고 STS7 last 3시드 평균도 base 이상인 조건을 "개선"으로 본다. 1시드 차이는 판정에 쓰지 않는다.
  - `sk_prior_4096_off`가 `sk_prior_4096`과 late dev 3시드 평균 0.3pp 이내면 "SK가 후반 안정화 스케줄을 대체한다"고 기록한다.
