# 자기 복원 가능 증강 (SRA) on 어휘 prototype DINO — 사전 등록

2026-12-02 학습 전 등록. 브랜치 `exp/self-recoverable-aug`(`exp/vocab-prototype-dino` a5a05a2에서 분기).
Optuna 탐색은 하지 않는다(파일명은 campaign 도구 규약).

## 목적

증강까지 모델이 스스로 만드는 자기지도가 가능한지 본다. EMA teacher가 어디를 바꿀지(자기 복원 가능성)와 무엇으로 바꿀지(자기 MLM 분포)를
정하고, 사람은 비율 ρ와 채우기 온도 τ_fill만 정한다.

- Q1. 자기 생성 증강이 설계된 증강(flow noise)을 대체하거나 보완하는가?
- Q2. 위치 선택 규칙(복원 가능성)이 효과의 원인인가?
- Q3. 증강자가 "자기 자신"(학습과 함께 진화)이라는 점이 효과의 원인인가?

## 기반 설정

- C1(vocab head 학습, K=30,522) + late_drop Phase B 선택 스케줄(C1 trial 30: 샤프닝 완화 u 0.78 시작 0.36, teacher 동결 0.92 = step 3694).
- config: `results/experiments/late_schedule_20261117/configs/confirm_C1_t30_s{101,102,103}.yaml`(Phase 2),
  `search_C1_t30_s42.yaml`(Phase 1). 선택 기록 `selection.json`, 결과 `results/analysis/C1_s10{1,2,3}_{best,last}.json`, `report.md`.
- C2는 쓰지 않는다(19% 동결 뒤 증강자가 고정되어 Q3를 검증할 수 없다).

## 구현 (`sra.*` 키; `sra.enabled`가 false이거나 키가 없으면 기존 경로와 bit-identical)

- 적격 위치: 특수 토큰·패딩·WordPiece 조각 제외(토큰이 `##`로 시작하거나 다음 토큰이 `##`로 시작). n_e < 3이면 n_rep = 0,
  아니면 n_rep = max(1, round(ρ·n_e)), n_cand = min(n_e, 2·n_rep).
- 선택 패스(student 뷰마다, teacher, no_grad): 적격 위치에서 무작위 n_cand개를 동시에 [MASK]로 바꾸고, self는 teacher backbone(EMA, teacher 입력
  임베딩) 마지막 층 hidden에 teacher vocab head(transform+decoder)를, external은 동결된 사전학습 bert-base-uncased MLM(tie 유지)을 적용한다.
  raw logit을 쓰고 centering·teacher temp·late schedule과 무관하다. s_i = −log softmax(logit_i)[x_i].
- 선택 규칙 `sra.select`: recoverable(s 최저 n_rep) / random / surprising(s 최고 n_rep).
- 채우기: 원래 토큰·특수 토큰·`##`·`[unused*]`를 뺀 top-k(20) 안에서 softmax(logit/τ_fill) 샘플링. 치환율은 정확히 n_rep/n_e.
- student 입력 = 치환된 id의 student 단어 임베딩. `sra.with_flow_noise=true`이면 그 위에 기존 flow noise를 같은 난수로 얹는다.
  teacher DINO target은 기존처럼 깨끗한 원문이다. K개 뷰의 선택 패스는 하나의 배치로 묶는다(이 브랜치의 학생 뷰 경로는 항상 배치 처리).
- 난수: SRA는 전용 generator(seed + 7919, CPU와 GPU 각각)만 쓴다. flow noise·배치 순서 난수는 SRA 유무·arm과 관계없이 같다.
  노이즈 없는 arm도 flow noise 호출을 그대로 하고(난수 소비 동일) student 입력만 교체한다.
- 키: `sra.enabled`(false), `rho`(0.15), `select`(recoverable), `augmenter`(self), `tau_fill`(1.0), `topk`(20), `with_flow_noise`(false).
  Phase 1 조기 중단용 `sra.early_stop`.

## Phase 0: 정합성 (학습 없이 판정; 실패하면 멈춘다)

1. `sra.enabled=false`로 C1 t30 s101 config를 300 step 돌려, 원래 confirm run과 components·evaluations 공통 키가 모두 같아야 한다(step < 299).
2. step 0 self 증강자의 MLM top-1 정확도(진단 문장 2,000개, 비특수 토큰 15% 고정 무작위 마스킹)가 external과 0.5pp 이내여야 한다.
3. 같은 2,000문장에 세 규칙을 적용해 바뀐 토큰의 불용어 비율(NLTK 179단어), 선택 위치 평균 s_i, 실제 치환율을 기록한다.
   치환율은 정확해야 하고, 불용어 비율 순서가 recoverable > random > surprising이 아니면 멈춘다.
4. 고정 20문장의 세 규칙 증강을 `examples_step0.md`로 남긴다. 5. SRA를 켰을 때 step 시간과 기준 대비 비율을 기록한다.

진단 문장: D1(Phase 0 포함) = rank_eval 문장 0–1999. D2 1,000개와 예시 20개 = 학습 코퍼스에서 `random.Random(20261202).sample`로
뽑은 고정 1,020문장(앞 1,000개 D2, 뒤 20개 예시). 모두 고정이며 학습 난수와 분리되어 있다.
(학습 전 수정, 2026-12-02: 처음 등록한 rank_eval 2000–3019는 파일이 2,048문장뿐이라 쓸 수 없었다.)

## Phase 1: (ρ, τ_fill) 탐색 (S1만)

- 격자 ρ ∈ {0.10, 0.15, 0.25} × τ_fill ∈ {0.7, 1.0} = 6 run, 4000 step, **seed 42**(Phase B 탐색 seed; Phase 2 seed는 쓰지 않는다).
- 목적함수: late dev(STS-B dev step 3500/3750/3999 평균). 최댓값 선택, 동률이면 작은 ρ, 그다음 큰 τ_fill.
- 그 밖의 하이퍼파라미터는 C1 선택값 그대로다. 신호 구조가 바뀌었는데 재튜닝하지 않았다는 점을 한계로 적는다.
- 조기 중단: step 500까지의 log step에서 H_pt/ln K ≥ 0.99 또는 batch_KL < 0.01이면 그 run을 멈추고 기록한다.

## Phase 2: 본 실험 (seed 101–103, 4000 step)

| arm | 설정 |
|---|---|
| A0 | C1 + 스케줄, flow noise만. late_schedule confirm C1 t30 s101–103을 재사용(같은 하네스·seed; Phase 0의 1번으로 확인) |
| S1 | recoverable + self, 노이즈 없음 (주 조건) |
| S2 | random + self, 노이즈 없음 (Q2) |
| S3 | recoverable + external, 노이즈 없음 (Q3) |
| S4 | surprising + self, 노이즈 없음 (역방향) |
| S5 | recoverable + self + flow noise (보완성) |

모든 SRA arm은 Phase 1의 (ρ, τ_fill)을 그대로 쓴다. STS7 test는 last(주)와 best, raw와 후처리(`eval_sts7.py --postprocess-corpus`,
학습 코퍼스 10,000문장으로 center / center_pc1 / center_pc2)를 모두 기록한다. A0의 같은 값은 `baseline_provenance.json`에 있다.

## 사전 등록 예측

기준: STS7 test(last, raw) 3시드 평균, 차이 임계 0.3pp, 3시드 중 2개 이상에서 같은 부호. 각 예측은 성립 / 기각 / 판정불가로 판정한다.

- **P1 대체 가능성:** S1 ≥ A0 − 0.3pp이면 성립.
- **P2 보완성:** S5 > A0 + 0.3pp이면 성립.
- **P3 위치 규칙:** S1 > S2 + 0.3pp이고 S2 > S4이면 성립. S4가 가장 낮다고 예측한다. S1 ≈ S2이면 "효과는 위치 선택이 아니라 치환 자체"로 기록한다.
- **P4 자기의 효과:** S1 > S3 + 0.3pp이면 공진화 이득, |차이| ≤ 0.3pp이면 증강자 정체는 무관(기여는 위치 규칙), S3 > S1 + 0.3pp이면 자기 증강자 퇴화(D1로 확인).
- **P5 공진화 고정점:** S1의 KL_pt_ps 하락 기울기(step 1000–3500 log step, 최소제곱 직선)가 S3보다 가파르면(더 음수) 성립. 3시드 중 2개 이상.
- **P6 기능어 편향 유지:** S1의 `sra_stopword_frac`이 학습 내내 random(S2의 같은 seed `sra_stopword_frac`)보다 높다.
  step 0–1000, 1000–2000, 2000–3000, 3000–4000 구간 평균이 네 구간 모두 높은 seed가 2개 이상이면 성립.

## 로깅

- log step: `sra_mean_s_selected`, `sra_mean_s_cand`, `sra_stopword_frac`, `sra_change_rate`(+ 계획 치환율).
- eval마다: D1 `sra_d1_mlm_acc`, D2 `d2_cos_teacher` / `d2_cos_external`(원문과 증강문의 cos, 고정 generator), D3 = KL_pt_ps(components).
- `examples_step{0,1000,2000,3000,4000}.md`(세 규칙, 고정 20문장). teacher 동결 시점은 `events.jsonl`의 `teacher_frozen`.

## Phase 3 (조건부, 이번 범위 밖)

P5가 성립하면 KL 목표 제어기(10 step마다 ρ를 피드백, 범위 [0.05, 0.4], EMA 0.9)의 설계안만 보고서에 적는다.

## GPU

공통 guard(계정 2개, 유휴 GPU ≥ 4개면 초과 허용, gs25009/gs25049 제외, GPU당 1 프로세스).
