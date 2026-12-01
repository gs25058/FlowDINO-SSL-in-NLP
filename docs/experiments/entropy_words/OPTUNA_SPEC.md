# 유효 단어 수 목표 teacher 온도 + 서브워드 마스크 — 사전 등록

2026-12-02 실행 전 등록. 브랜치 `exp/vocab-prototype-dino`. Optuna 탐색은 하지 않는다(파일명은 campaign 도구 규약).

## 동기와 사전 사실

teacher 온도를 시간표(warmup·최종 온도·후반 완화) 대신 "target이 몇 개 단어에 퍼지는가"(유효 단어 수 W = exp H)라는 목표 하나로 정한다.
실행 전 기록으로 확인한 사실:

- 후반 teacher 엔트로피(late_schedule confirm s101–103 평균): C2 H/lnK 0.039 → W ≈ 1.5, C1 0.227 → W ≈ 10.
- 피드백 제어기로 같은 목표를 맞춘 [target shaping](../target_shaping/RESULTS.md) `ent` 변형(C2, seed 101, 마스크 없음):
  W 1.7 / 2.8 / 7.9 / 62에서 late dev −0.32 / −0.17 / −2.86 / −6.39, STS7 −0.03 / +0.51 / −0.12 / −2.78.
- 두 캠페인을 합친 분석에서 base 엔트로피와의 거리와 late dev 변화의 순위 상관은 C2 −0.87이었다.

따라서 W* 2–4는 중립 근처, 8 이상은 손해가 예상된다. 이번 실험의 새 요소는 서브워드 마스크와의 결합, 매 step 이분 탐색(피드백 대신),
τ_t ≤ τ_s 상한, teacher 동결 유무 비교다.

## 구현 (`loss.teacher_entropy_words`; 키가 없으면 기존 경로와 비트 단위로 같다)

- 매 step centering·마스크를 적용한 teacher 점수의 배치 평균 엔트로피 H̄(τ) = ln W*인 τ를 log 영역 이분 탐색 8회로 찾는다
  (범위 [0.01, τ_s]). 사용하는 τ는 log 영역 EMA(β 0.9). 처음 50 step은 `warmup_teacher_temp`로 고정한다.
- warmup 램프와 late 완화(`teacher_temp_late_*`)를 대체한다. 피드백 제어기·Sinkhorn·개입과의 조합은 코드에서 거부한다.
- 후반 `effective_words` = exp(H_pt)를 기록한다.

## 조건 (C2 t35 confirm config, seed 101, 4000 step, 모두 서브워드 마스크 + hub_window 2048)

| 이름 | W* | teacher 동결 |
|---|---|---|
| ew2_freeze / ew2_nofreeze | 2 | 19% / 끔 |
| ew4_freeze / ew4_nofreeze | 4 | 19% / 끔 |
| ew8_freeze / ew8_nofreeze | 8 | 19% / 끔 |
| ew16_nofreeze | 16 | 끔 |

기준: 같은 seed의 C2 base·전체 mask(`sinkhorn_prior_20261201`), C2 서브워드 마스크(`subword_mask_20261202`, 동결 19%, 시간표 온도).
재현 관문: C2 seed 101 기준 config 60 step이 원래 confirm run과 같아야 한다. GPU: 공통 guard(2개, 유휴 GPU ≥4개면 초과 허용).

## 측정과 판정 (사전 고정, 1시드 선별)

- 주 지표: late dev(step 3500/3750/3999), STS7 last. 보조: 후반 `effective_words`, `teacher_temp` 궤적, batch_KL, 허브 점유율.
- 학습 후: STS 오차 진단 Δ(C2 s101 teacher 분할), MTEB(정규화) — late dev가 서브워드 마스크 기준 이상인 조건만.
- 기각: 후반 batch_KL이 C2 base(15.14)의 절반 이하.
- 3시드 확인 후보: late dev가 C2 서브워드 마스크 s101 이상이고 STS7도 그 이상인 조건. 1시드 차이는 우열 판정에 쓰지 않는다.
- 동결 비교: 같은 W*에서 동결 끔과 19%의 late dev 차이를 기록한다(판정 없음).
