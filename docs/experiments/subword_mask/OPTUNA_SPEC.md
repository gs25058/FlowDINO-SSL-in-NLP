# 서브워드만 마스크 — 사전 등록

2026-12-02 실행 전 등록. 브랜치 `exp/vocab-prototype-dino`. Optuna 탐색은 하지 않는다(파일명은 campaign 도구 규약).

## 동기

[Sinkhorn prior 실험](../sinkhorn_prior/RESULTS.md)에서 전체 마스크(special, subword, punct, stopword, number)만 3시드 개선이었다
(C2 late dev +0.38, STS7 +0.52; C1 +0.07, +0.25). base teacher(seed 101, 학습 문장 2,048개, 후반 τ)의 target 확률 중
마스크 대상에 간 비율은 C1 8.9%, C2 7.5%이고, 그중 서브워드(`##`)가 C1 7.6%, C2 5.9%로 대부분이었다. top-1이 마스크 대상인 문장은
약 7%이며 대부분 `##pac`, `##ʿ` 같은 서브워드였다. 불용어·특수 토큰은 0.2% 이하였다. 이 실험은 개선의 원인이 서브워드 제거인지 확인한다.

## 조건

- `mask_subword`: `teacher_prototype_mask` = [subword]만(30,522 중 5,828 제외). `hub_window` 2048(진단 전용). 그 밖은 기준 config 그대로.
- 기준 C1 t30, C2 t35(late_schedule confirm config) × seed 101–103 = 6 run, 각 4000 step.
- 비교 대상 `base`와 전체 `mask`는 `results/experiments/sinkhorn_prior_20261201`의 같은 seed run(같은 코드 경로, 커밋 e2f5904)을 짝으로 쓴다.
- 재현 관문: C1·C2 seed 101 기준 config를 이 소스로 60 step 실행해 원래 confirm run 기록의 공통 키가 같아야 한다.
- GPU: 공통 guard, 2 slot.

## 측정과 판정 (사전 고정)

- 주 지표: late dev(step 3500/3750/3999), STS7 last. 보조: 후반 batch_KL, `H_pt_norm_eff`, 허브 점유율. MTEB(정규화) seed 101.
- **서브워드가 원인:** `mask_subword`와 전체 `mask`의 3시드 평균 차이가 late dev와 STS7 모두 0.2pp 이내.
- **다른 범주도 기여:** `mask_subword`의 3시드 평균이 전체 `mask`보다 late dev 또는 STS7에서 0.2pp를 넘게 낮다.
- 1시드 차이는 판정에 쓰지 않는다. C2를 주 판정 대상으로 본다(전체 mask의 개선이 C2에서 세 시드 모두 일관됐다).
