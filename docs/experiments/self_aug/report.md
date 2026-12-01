# 자기 복원 가능 증강 (SRA) — 중간 보고서

기록: 2026-12-02. **중간 보고서**다. Phase 0·1은 완료, Phase 2는 15 run 중 9 run(seed 101 전체, seed 102의 S1–S4)만 끝났다.
P1–P6 판정은 3시드가 모두 나온 뒤 한다. 사전 등록: [OPTUNA_SPEC.md](OPTUNA_SPEC.md). 관련 연구: [related_work.md](related_work.md).
Campaign(main checkout `results/experiments/`): `self_aug_phase0_20261202`, `self_aug_phase1_20261202`, `self_aug_phase2_20261202`.

## Phase 0: 정합성 (모두 통과)

| 항목 | 결과 |
|---|---|
| SRA 끈 300 step vs 원래 confirm C1 t30 s101 | components·evaluations 공통 키 전부 동일 |
| step 0 MLM top-1 (2,000문장, 15% 마스킹) | self 56.99%, external 56.99% (차이 0.0pp) |
| 불용어 비율 (바뀐 토큰) | recoverable 48.0% > random 37.0% > surprising 24.2% |
| 선택 위치 평균 s_i (후보 평균 2.82) | 0.66 / 2.77 / 4.98 |
| 치환율 | 15.06%, 1,933문장 모두 정확히 n_rep |
| step 시간 | 0.200 s vs 0.149 s (1.34×) |

## Phase 1: (ρ, τ_fill) 탐색 (S1, seed 42, late dev; 기준 C1 flow noise 78.28)

| ρ \ τ_fill | 0.7 | 1.0 |
|---|---|---|
| 0.10 | **76.99** (best 78.35 @2000) | 76.04 (best 78.45 @2000) |
| 0.15 | 76.83 (best 78.25 @2000) | 76.37 (best 77.82 @2000) |
| 0.25 | 73.63 (best 77.06 @750) | 73.01 (best 76.20 @1750) |

선택: ρ 0.10, τ_fill 0.7. 조기 중단 없음. τ_fill 0.7이 모든 ρ에서 낫고, ρ 0.25는 크게 떨어진다. 대부분 step 2000에 정점이 있고 이후 하락한다.
재튜닝 없이 C1 하이퍼파라미터를 그대로 쓴 점은 한계다.

## Phase 2 중간 결과 (ρ 0.10, τ_fill 0.7)

STS7 test ×100. last raw / last 후처리(center_pc2) / best raw(step). A0은 late_schedule confirm C1 t30 재사용.

| arm | seed 101: late dev | last raw / pc2 | best (step) | seed 102: late dev | last raw / pc2 | best (step) |
|---|---|---|---|---|---|---|
| A0 flow noise | 78.29 | 68.77 / 68.65 | 68.77 (3999) | 77.95 | 69.26 / 69.14 | 69.64 |
| S1 recoverable + self | 77.47 | 70.24 / 70.04 | 70.85 (1000) | 77.02 | 69.93 / 69.77 | 71.21 (2000) |
| S2 random + self | 73.42 | 67.72 / 67.48 | 69.96 (1500) | 74.41 | 68.54 / 68.22 | 70.00 (1500) |
| S3 recoverable + external | 78.46 | 70.70 / 70.60 | 70.57 (2500) | 78.54 | 70.23 / 70.18 | 70.15 (2000) |
| S4 surprising + self | 72.19 | 66.58 / 66.27 | 69.00 (750) | 71.51 | 66.15 / 65.85 | 68.74 (1500) |
| S5 recoverable + self + noise | 78.52 | **71.06 / 70.86** | 71.40 (2000) | — | — | — |

두 시드에서 같은 방향인 관찰(판정 아님):

- STS7 last는 S1·S3가 A0보다 높고(+0.7–1.9), 위치 규칙 순서 recoverable > random > surprising이 일관된다(P3 방향).
- S1은 late dev가 A0보다 낮지만(−0.8, −0.9) STS7 test는 높다. dev와 test가 엇갈린다.
- S3(고정 외부 증강자)는 late dev도 A0 이상이고 best−last 차이가 거의 없다(후반 하락 없음). S1보다 late dev +1.0–1.5.
- S5(seed 101)는 late dev와 STS7이 모두 가장 높다(P2 방향).

## 진단

**D1: 증강자 MLM top-1 (%)**, step 0 / 1000 / 2000 / 3000 / 3999:

| arm | seed 101 | seed 102 |
|---|---|---|
| S1 | 57.0 / 49.7 / 36.8 / 28.7 / 25.4 | 57.0 / 47.5 / 36.2 / 29.1 / 25.8 |
| S2 | 57.0 / 50.0 / 38.2 / 30.8 / 27.8 | 57.0 / 48.8 / 40.5 / 33.9 / 30.3 |
| S4 | 57.0 / 50.7 / 42.2 / 34.9 / 31.1 | 57.0 / 49.3 / 38.4 / 31.8 / 28.9 |
| S5 | 57.0 / 49.2 / 36.7 / 29.0 / 25.9 | — |
| S3 (external) | 57.0 고정 | 57.0 고정 |

self 증강자(EMA teacher backbone + vocab head)는 DINO 목적으로만 학습되므로 MLM 능력이 단조롭게 떨어진다(57% → 25–31%).
예시에서도 step 0의 "his father was **from** sephardic …"가 step 4000에는 "his **synagogue** was of sephardic …",
"at **hourly** minute headways"처럼 문법이 깨진 치환으로 바뀐다(S1 s101, `examples_step{0,4000}.md`).

**D2: 원문–증강문 cos** (step 0 / 2000 / 3999): teacher 기준은 self arm에서 0.96–0.97로 거의 일정하고 S3에서는 0.971 → 0.980으로 오른다.
external BERT 기준은 self arm에서 0.966–0.971 → 0.953–0.958로 내려간다(증강이 외부 기준으로 점점 의미를 더 바꾼다). S3는 0.971로 일정하다.

## 잠정 해석

1. 쉬운(복원 가능한) 위치를 소량 바꾸는 증강은 불변성 학습에 도움이 되고, 어려운 위치를 바꾸면 해롭다. 마스킹 위치 선택 연구의 주류(어려운 곳이 유리)와
   반대이며, 목적함수 차이(복원 vs 불변)와 InfoMin의 "최적 공유 정보" 관점으로 설명할 수 있다([related_work.md](related_work.md)).
2. "자기 자신이 증강자"인 것은 지금까지 이득이 아니다. MLM 학습이 없는 self 증강자는 퇴화하고, 고정 외부 증강자(S3)가 더 좋다.
   ELECTRA류의 공동 학습 생성기는 MLM을 계속 학습한다는 점이 다르다.
3. 자기 생성 증강과 flow noise는 보완적일 가능성이 있다(S5, 1시드).

## 남은 작업

Phase 2의 남은 6 run(S5 s102, seed 103 전체) → P1–P6 판정, D1–D3 곡선, P5 KL 기울기 회귀, P6 불용어 비율 구간 비교, 최종 보고서.
Phase 3(KL 목표 ρ 제어기)은 P5 성립 시 설계안만 적는다.
