# 문맥 단어 분포 예측 v2 — 사전 등록

2026-11-17 학습 시작 전 등록. 브랜치 `exp/context-word-v2`(출발 `exp/vocab-prototype-dino` 632200c).
이 파일을 커밋한 뒤 학습을 시작하며, test 결과를 본 뒤 설정·범위·판정 규칙을 바꾸지 않는다.

## 왜 v2인가

v1(`results/experiments/context_word_20261117`, 8/10 후보에서 사용자 요청으로 중단)은 설계 의도와 세 군데가 어긋났다.

1. 목적함수·checkpoint 선택이 dev best였다. 질문은 "문맥 target이면 초반 peak 이후에도 계속 좋아지는가"인데,
   dev best는 초반 peak형 설정을 고른다(v1 trial 5: R best 77.06, last 73.90).
2. R만 튜닝하고 A·U는 R의 설정을 따라갔다. R−U에는 맞는 짝이지만 R−A는 R 쪽으로 기운다.
3. late_drop 개입 실험(같은 날 완료)에서 후반 하락의 원인이 teacher sharpening과 EMA teacher로 확인됐다
   (sharpen_off 회복률 +0.68~+0.99, teacher_freeze +0.65~+0.91; centering·cov-iso·노이즈는 원인 아님).
   v1은 이를 반영하지 않아 "문맥이 해롭다"와 "날카로운 teacher가 문맥 target에서 불안정하다"를 가를 수 없다.

v1의 seed 42 결과(R<A 6/7, R<U 6/7)는 참고 기록이며 v2의 판정에 쓰지 않는다.

## 고정되는 것 (v1과 동일)

- 기준 설정: vocab_proto C2 trial 3(동결 MLM 단어 head, mean+L2) + `teacher_input: ema` + context_wikipedia_v2 train
  134,777행 = v1 base. `configs/context_word_v2/base.yaml`은 v1 base와 값이 같고 데이터 경로만 상대 경로다.
- student: noisy solo B 3뷰. teacher: clean full EMA. target `p = (1−α)·p_B + α·p_context`(확률 혼합, 같은 center·온도).
  context 입력은 같은 문단 좌우 2..3문장, B 제외, `[CLS]+left+right+[SEP]` mean pooling.
- A: α=0(문맥 없음). R: 실제 문맥. U: 다른 문서의 좌우 토큰 수가 같은 문맥.
- 노이즈·데이터 순서·초기값은 같은 seed에서 모든 run이 같다(감사). 4,000 step, batch 32.
- 코드: v1 snapshot의 `src/context_word.py`와 loss/train 변경을 그대로 옮겼고, late_drop의 `src/intervention.py`
  hook과 합쳤다. 두 기능 모두 키가 없으면 실행되지 않는다.

## 바뀌는 것

- **목적함수와 선택:** seed 42 late dev = STS-B dev(768d mean) step 3500/3750/3999 평균.
- **sharpening 스위치 탐색:** `sharpen_off_step` ∈ {500, 750, …, 4000}(정수, 250 간격). 그 step부터 teacher 온도 = student 온도.
  4000은 "끄지 않음"이며 이때 개입 키를 넣지 않아 v1과 같은 경로를 탄다.
- **A 독립 튜닝:** R-study와 A-study를 따로 둔다(같은 sampler 설정·예산). U는 매 라운드 R과 같은 설정으로 실행하는 짝 대조군이다.
- **lockstep:** 라운드 n마다 R-study trial n과 A-study trial n을 ask하고, R_n, U_n(R_n 설정), A_n을 GPU 최대 2개로 돌린 뒤
  두 study에 tell한다. GPU 완료 순서는 TPE 제안 순서를 바꾸지 않는다.

## 탐색 공간

| 축 | 범위 | R | A |
|---|---|---|---|
| backbone lr / C2 trial 3 | [0.5, 1.5] log | ✓ | ✓ |
| student temp / C2 trial 3 | [0.75, 1.25] log | ✓ | ✓ |
| teacher/student 온도 비율 | [0.4, 0.9] | ✓ | ✓ |
| mean λ / C2 trial 3 | [0.5, 2] log | ✓ | ✓ |
| cov λ / C2 trial 3 | [0.5, 2] log | ✓ | ✓ |
| sharpening off step | {500, …, 4000} step 250 | ✓ | ✓ |
| 문맥 혼합 α | [0.05, 0.6] log | ✓ | — |

TPE seed 20261118, startup 4, multivariate. 라운드 10개 = 30 run(R 10, U 10, A 10). pruning 없음.
anchor: R-study (α 0.25, switch 1000), (α 0.10, switch 1000). A-study (switch 1000), (switch 4000). 나머지 축은 C2 trial 3 값이다.

## 포팅 검증 (자동, 실패 시 중단)

- 라운드 0의 R/U/A는 v1 trial 0과 같은 설정에 switch 1000만 다르다. step 1000 이전의 components/evaluations 기록이
  v1 trial 0의 R/U/A와 정확히 같아야 한다.
- 라운드 1의 A(switch 4000)는 v1 trial 0의 A와 같은 설정이다. 전 구간 기록이 정확히 같아야 한다.
- 학습 전: 기존 테스트 전부 + context-word 수치 검증(α=0의 legacy bit 동일성, 확률 혼합 gradient, center 1회 갱신,
  context에서 B 제외) + 개입 테스트 + v2 runner 테스트(가짜 학습) 153개 통과.

## 확인과 test

- R-study에서 late dev가 가장 높은 라운드의 설정으로 R·U를, A-study에서 가장 높은 설정으로 A를 seed 43/44에서 재학습한다(6 run).
  seed 42는 탐색 run을 재사용한다. `selection.json`은 확인 run 전에 동결한다.
- 동결 후 3 arm × seed 42/43/44 × {last, best}의 STS7 test(raw, mean+L2)를 평가한다(18 eval). MTEB는 패키지가
  설치돼 있지 않고 활성 실험의 환경을 바꾸지 않는 규칙 때문에 이번 범위에서 제외한다.

## 사전 등록 판정 (STS7 test, last checkpoint, seed 42/43/44 짝 차이)

- **H1 R − U(실제 문맥의 내용 효과):** 평균 Δ ≥ 0.003, 3 seed 중 2개 이상 양수, 그리고 새 seed 43·44 모두 양수이면 성립.
  평균 Δ ≤ 0이고 2개 이상 비양수이면 기각. 그 외 판정불가. seed 42는 R을 고른 seed이므로 새 seed 조건을 둔다.
- **H2 R − A(각자 튜닝된 문맥 없음 대비):** H1과 같은 규칙.
- **H3 R의 지속 개선:** dev last > dev@step1000인 seed가 2개 이상이면 성립, 아니면 기각. A의 같은 값을 함께 보고한다.
- best checkpoint 결과, 선택된 sharpening switch와 α, v1과의 차이를 함께 보고한다.
  3 seed로 통계적 유의성을 주장하지 않는다. C0 t13(STS7 67.10)은 학습 데이터(wiki1m)가 달라 짝 비교 대상이 아니다.

## 개정 1 (2026-11-17 19:40, 사용자 요청: 긴급, 계정 GPU 2개 제한 해제)

- 첫 campaign `context_word_v2_20261117`은 smoke 3개 통과 뒤 라운드 0이 step 약 640일 때 중단했다. 완료된 탐색 run은 없고 결과도 보지 않았다.
- 새 campaign `context_word_v2_20261117b`는 2라운드를 한 묶음으로 동시에 6 run 돌린다. 묶음 안에서는 R_n, A_n, R_n+1, A_n+1 순서로 ask하고,
  TPE는 constant liar로 진행 중 trial을 반영한다. tell은 묶음이 끝난 뒤 라운드 순서대로 하므로 GPU 완료 순서는 결과를 바꾸지 않는다.
  탐색 공간·예산(10라운드)·anchor·목적함수·선택·판정 규칙은 바꾸지 않는다. 다만 v2 원안의 순차 TPE와 제안 순서가 다를 수 있다.
- `scripts/gpu_guard.py`의 계정 상한은 `FLOWDINO_MAX_GPU_PROCESSES`(기본 2)로 바꿀 수 있다. 이 campaign은 6이다.
  gs25009/gs25049 점유 GPU 제외, GPU당 한 프로세스, free memory ≥ 35 GB와 utilization < 30% 조건은 그대로다.
- 확인 6 run과 STS7 평가 18개도 최대 6개씩 동시에 돌린다.

## 예산과 실행

smoke 3(60 step) + 탐색 30 + 확인 6 = 39 학습, STS7 18 eval. run당 13–16분, GPU 최대 2개로 약 6–7시간.
모든 학습·평가는 `scripts/gpu_guard.py --gpu auto`를 거친다. controller는 `setsid nohup`, 불변 source snapshot으로 실행한다.
