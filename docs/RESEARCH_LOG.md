# FlowDINO 연구 작업 기록 (2026-08-19 ~ 2026-12-09)

FlowDINO는 라벨 없는 영어 문장으로 문장 임베딩을 학습하는 연구다. 이 문서는 심화 R&E 공식 연구일자 기준으로 지금까지의 작업 내역, 실험 로그, 결과, 판단 근거를 정리한 기록이다. 수치의 출처는 저장소의 보고서·커밋·결과 파일이고, 출처가 없는 값은 쓰지 않았다.

## 1. 작성 기준

### 1.1 공식일자 배정

공식 연구일자는 다음 13개다.

| 일자 | 비고 |
|---|---|
| 8/19, 8/26 | |
| 9/2 | 연구의 날 |
| 9/8 | 수요일 시간표였다고 함(확정 아님) |
| 9/9, 9/16, 9/23, 9/30 | |
| 10/21, 10/28 | |
| 11/4, 11/11 | |
| 11/25 | 심화 R&E 컨퍼런스 |

공식일자가 아닌 날 한 작업은 달력상 가장 가까운 공식일자에 묶었다. 같은 거리면 더 늦은 날짜로 보냈다. 11/25 이후의 작업은 가장 가까운 공식일자가 11/25뿐이므로 모두 11/25 항목에 넣었다. 각 항목 안에는 실제 작업 날짜를 `MM/DD`로 따로 적었다. 시각은 KST다.

### 1.2 근거 자료와 빈 구간

- Git: 전 브랜치와 `archive/*` 태그의 커밋 이력(8/25~12/1). 부록에 전체 목록이 있다.
- 실험 산출물: `results/` 아래 로그·보고서·Optuna 기록과 파일 수정 시각(9/2~12/4), `docs/experiments/*`와 각 실험 브랜치의 문서.
- 작업 세션 기록: Claude Code 세션은 11/13 이후 것만 서버에 남아 있고, Codex 세션은 10/21~11/21이다. 사용자 지시와 결정은 이 기록에서 가져왔다.
- 8/19: 서버에 이 날짜의 기록이 없다. 저장소는 8/24~8/25에 만들어졌고, 이 날짜 항목은 그 전 단계(중간보고서 시점)를 저장소 문서에서 역으로 정리한 것이다.
- 8/26 이전 세션 대화와 9월 대화 원문은 남아 있지 않다. 9월의 판단 근거는 당시 커밋 메시지, 보고서, 나중에 CLAUDE.md로 옮겨 적은 메모에서 가져왔다.
- 9/17~9/27의 R14~R19는 임대 단일 GPU 서버(RTX 6000 Ada)에서 수행했다. 이 서버의 기록은 `archive/*` 태그 커밋에만 남아 있고, 10/21에 이 서버로 돌아왔다.
- 9/23 공식일자 근처(9/17~9/26)와 10/1~10/20에는 실험 기록이 없다. 9월 말~10월 중순 사이에 따로 한 작업이 있었는지는 서버 기록으로 확인할 수 없다.

### 1.3 수치 읽는 법

- STS-B dev는 0~1 Spearman, STS7은 STS12–16·STS-B·SICK-R 7개 test 평균을 ×100으로 적었다. 따로 적지 않았으면 후처리 없는 raw 값이다.
- 단일 시드 결과는 시드 수를 명시했고, 3시드 이하 결과로 통계적 유의성을 주장하지 않는다.
- 실험 계열 이름(R1~R19, C0~C3 등)은 당시 보고서의 이름을 그대로 썼다. 코드의 `R12`(pooling을 견디는 뷰)와 run 이름 `r12_bert_noise_optuna_*`(노이즈 분포 튜닝 검증 run)는 다른 것이다.

## 2. 한눈에 보기

| 공식일자 | 실제 작업 기간 | 핵심 작업 | 핵심 결과 |
|---|---|---|---|
| 8/19 | (기록 없음) | 중간보고서 시점의 dropout DINO 기준선 | 기준선 STS-B 70.6, 250 step 이후 하락 |
| 8/26 | 8/24~8/26 | 저장소 신설, METHOD.md 확정, 노이즈 뷰 DINO 구현, R1~R5 매트릭스, 체크포인트 소급 진단 | ModernBERT에서 학습 불안정, R5(스케줄)가 붕괴 완화 |
| 9/2 | 9/2~9/3 | BERT 이식, alignment/uniformity 상시 측정, KoLeo·uniform push, Optuna 도입, 전 체크포인트 재채점 | STS 정체 원인은 uniformity 압력 부재, KoLeo×lrsplit Optuna 0.682 |
| 9/8 | 9/6~9/8 | cov_iso, 스케줄 튜닝, SimCSE 재현, head 재초기화, pooled 정렬 항 | r8 STS-B dev 0.712, SimCSE 재현 평가 파이프라인 검증 |
| 9/9 | 9/9 | head 공간별 STS 평가, flow-noise 분포 Optuna | 노이즈 t를 넓고 높게(t35) |
| 9/16 | 9/15~9/19 | 챔피언 2시드 검증, R11~R13, R14~R15, R18 | 챔피언 0.7333, 후반 샤프닝·구조 노이즈·토큰 목표 모두 무효 |
| 9/23 | 9/20 | R18 광역 튜닝, 4000 step 예산 | 4000 step 연장 +0.013 STS, +2.5 STS7 |
| 9/30 | 9/27~9/28 | R19(gram 변환 InfoNCE) 기각, L_iso 제거 ablation | 노이즈 뷰 60.06 → +L_iso 64.23 |
| 10/21 | 10/21~10/22 | 학습 전 구간 dense 궤적 재실행(발표 그림 3) | FlowDINO 4000 step dev 0.7346, SimCSE 7700 step 0.7938 |
| 10/28 | 10/28~10/29 | 공분산 정규화 완화, 19축 공동 Optuna, 코드 리팩토링 | dev 동률(판정불가), STS7 65.69 → 67.10 |
| 11/4 | 10/30~11/5 | bottleneck 코사인·iso, 직접 256d DINO, 손실 동역학 분석 | 세 실험 모두 768d STS7 하락 |
| 11/11 | 11/10~11/17 | clean EMA, 약한 학생 뷰, 문맥 실험, 어휘 prototype, 후반 하락 원인 | 어휘 prototype + 후반 스케줄 STS7 69.1~69.3 |
| 11/25 | 11/18~12/9 | 문맥 단어 분포, SentEval·MTEB, 오차 진단, target shaping, Sinkhorn, 서브워드 마스크, SRA | 최고 STS7 70.77(SRA), SimCSE와 군집화 우위·쌍 분류 열세 |

## 3. 날짜별 기록

### 3.1 8/19

기록이 없는 날이다. 저장소 문서에서 확인되는 이 시점의 상태는 다음과 같다.

- 심화 R&E 중간보고서와 중간발표 자료(8/24에 `referecne_files/`로 복사)가 있고, 그 시점의 dropout 기반 DINO 실험이 외부 기준선이다. 기준선은 STS-B Spearman 70.6, 250 step 이후 하락, effective rank 감소다.
- 연구 질문은 dropout 뷰 대신 flow matching식 가우시안 노이즈 보간 뷰를 쓰면 이 하락이 사라지는가다. 성공 기준은 "STS 피크 70 이상이면서 피크 후 500 step 하락폭이 기존보다 작을 것"으로 사전 등록되었다(8/25 CLAUDE.md).

### 3.2 8/26 (실제 8/24~8/26)

저장소를 새로 만들고 방법 명세와 첫 실험 매트릭스를 끝냈다.

**명세 확정과 구현 (8/25)**
- 이전에 참고하던 옛 저장소 코드가 중간보고서의 70.6을 낸 코드가 아니라 이후 다른 방향(Matryoshka cosine/KL, Muon+AdamW)으로 발전한 코드임을 브랜치 전체 grep으로 확인했다. 그래서 참고 PDF를 기준으로 METHOD.md를 다시 썼다.
- 확정한 사항: 백본 ModernBERT-base, 노이즈 제외 판정은 attention mask가 아니라 special tokens mask, batch-KL은 대칭화 KL과 무작위 256쌍, head는 256 bottleneck 2층 MLP + weight-norm 8192, 데이터는 FineWeb 대신 `wiki1m_for_simcse`(10자 미만 제거 985,723문장). effective rank·max singular value 비율은 기존 코드가 없어 공식을 문서화하고 새로 구현했다.
- 구현 순서: 데이터 준비·μ/σ 통계 → `FlowNoiseAug`(테스트 5개) → `DINOLoss`/velocity loss(테스트 6개) → 학습 루프와 R1a 스모크 → R1b/c·R2~R4 설정과 매트릭스 → 체크포인트 저장과 7-task 평가.

**R1~R4 매트릭스 결과 (`results/summary.md`, ModernBERT, 7-task 평균)**

| run | 평균(시드 42 / 43) | 설명 |
|---|---|---|
| R1a/b/c | 0.482/0.486, 0.510/0.472, 0.502/0.516 | t 고정 0.10/0.25/0.50 |
| R2 anchor curriculum | 0.482/0.492 | 3000 step 연장은 0.420으로 하락 |
| R3 consistency curriculum | 0.497/0.466 | |
| R4 anchor curriculum + velocity | 0.505/0.488 | 3000 step 연장은 0.417로 하락 |

**R5 시리즈와 진단 (8/26)**
- R5: marginal usage entropy와 teacher_temp·momentum 스케줄을 추가했다(`a454604`). 이후 BERT에서도 붕괴를 해결한 변경으로 확인됐다.
- 체크포인트 소급 분석(Part A), 진단 로깅 확장(Part B), r2/r5d 진단 재실행(Part C)을 수행하고 `results/analysis_v2.md`로 정리했다. 결론:
  - STS 고점이 0.70 근처에 갇히는 이유는 uniformity 부족이다. alignment는 SimCSE와 같은 자릿수다.
  - "step 250 피크"는 실제로는 step 150~500의 넓은 평탄부이고, effective rank 감소가 STS 하락보다 먼저 시작된다.
  - r2의 붕괴는 신호 고갈이 아니라 억제되지 않는 자기강화 샤프닝이다. r5d는 신호가 정상 감쇠하며 수렴한다.
- 데이터 결함 하나를 발견했다. `r2_anchor_curriculum` 체크포인트가 이전 세션의 3-step 회귀 테스트로 덮어써져 있어 Part A 값이 비정상이었다. 정상 수치는 1500 step 재실행(`r2_diag`)으로 대체했다.
- run별 로그 폴더로 정리(`0b60fee`), 내부 문서(CLAUDE.md, METHOD.md)와 결과물, 개인 참고 파일을 저장소 추적에서 제외(`70078da`, `3f7a2eb`).

### 3.3 9/2 (연구의 날, 실제 9/2~9/3)

- 지표 정비: alignment/uniformity를 모든 run의 상시 평가 지표로 추가했다. 이 과정에서 uniformity가 STS 쌍끼리만 계산되던 버그를 고쳤다(무작위 쌍으로 계산하면 -0.4가 -1.3~-2.6으로 바뀐다).
- BERT 이식: Table 1의 lr 5.4e-4는 post-LN BERT를 완전히 붕괴시킨다(effective rank ≈ 1). R5의 teacher_temp warmup과 momentum ramp가 이 붕괴를 해결했다(effective rank ≈ 220, STS 0.61). 9/3에 팀과 합의해 SimCSE와 공정 비교를 위해 이후 모든 실험을 `bert-base-uncased`로 진행하기로 했다.
- 팀원 제안으로 uniform push centering을 구현하고(`centering-uniform-push` 브랜치, PR #1 병합), teacher용 임베딩 공간 uniformity push, KoLeo 정규화, head lr 분리와 LN/bias weight decay 제외, grad clip을 추가했다.
- 운영 기반: TensorBoard 로깅(기존 로그 소급 변환, 타임스탬프별 묶음, Optuna 하이퍼파라미터 탭), Optuna 탐색 인프라(`scripts/tune.py`).
- 전 체크포인트 소급 재채점(`results/analysis/rescore.md`): first-last pooling과 center/주성분 제거를 적용하면 STS-B dev가 크게 오른다(예: ModernBERT r1b 0.625 → 0.705). 다만 후처리가 평가 셋 통계를 쓰므로 보고 수치는 후처리 없는 raw로 하기로 했다.
- KoLeo × lrsplit Optuna(30 trial, 750 step, 시드 42): 최고 trial 27이 0.6822. 한 trial(12)만 네 축이 동시에 극단일 때 붕괴했고, 그 trial을 빼면 koleo_λ(+0.59)·head_lr(+0.43)·grad_clip(+0.48)이 높을수록 좋다. 수동 grid 최고(0.666)보다 높다. 1500 step 확인 run은 0.6816/0.6652.
- KoLeo λ 감쇠 스케줄: 후반 alignment 표류는 멈췄지만(P-KS1 성립) 4개 run 모두 최종 STS가 상수 λ보다 낮아 기각했다. alignment 개선만으로 STS 개선을 가정하지 않는다는 교훈을 남겼다.

### 3.4 9/8 (실제 9/6~9/8)

- cov_iso 도입(9/6, `d3f9415`): 배치 평균과 2차 모멘트를 EMA로 추적해 분포 통계량에 페널티를 거는 정규화다. 표본이 표본을 직접 미는 쌍별 반발(KoLeo)과 구분하려는 설계다. 최초 스펙의 ×D 스케일은 gradient가 약 300배 커져 즉시 rank-1 붕괴를 일으켜 제거했다.
  - 수동 grid(λ ≤ 2)에서는 무효과였으나 Optuna(λ ≤ 8)에서 KoLeo를 이겼다(0.703 vs 0.6822, 750 step). cov_iso는 KoLeo와 달리 후반 alignment를 해치지 않는다. 1500 step 2시드 검증(r7, 9/6 22:31~22:56)은 trial 35가 0.6779.
- 스케줄 튜닝(9/6 23:00~9/7 03:48, 60 trial, 1500 step): 60개 중 55개가 기준을 넘었다. warmup이 4~6배 길었던 것이 원인이었고, 두 warmup을 따로 탐색해 LR warmup 기간이 범인임을 가렸다(상관 -0.82 vs teacher_temp warmup -0.37). 승격 config `r8`은 평균 0.7120(0.7173/0.7066)으로 +0.034, 피크 후 하락 -0.001/-0.002라서 사전 등록 성공 기준을 처음 충족했다. 750 step 순위와 1500 step 순위의 Spearman은 +0.19에 그쳐, 상위 1개만 검증하면 틀린다는 규칙을 세웠다.
- SimCSE 재현(9/7): 공식 체크포인트를 우리 평가 코드로 다시 재면 avg7 76.29로 논문(76.25)과 소수점 둘째 자리까지 같다. 공식 설정 재현 학습은 1 epoch 중 7,700 step에서 중단했고(사용자 지시) best가 STS-B dev 0.8049, avg7 73.78이다. 예산을 맞춘 비교(batch 32, 1500 step)에서 SimCSE는 0.6042다.
- R9 head 주기 재초기화(9/8, 3000 step 2시드): 대조군 0.7042가 student만 리셋한 0.6970보다 높다. 동기 리셋은 두 head logit이 같아져 KL이 공짜로 충족된다. 기각.
- R10 pooled 정렬 항(BYOL식, 9/8 19:32~): λ 0.5는 0.6785, λ 0.1은 0.6996으로 r8(0.7120)보다 낮다.
- 정리: 의존성 선언 정리와 `configs/base.yaml` 복구, 클론부터 실행까지 README(9/8).

### 3.5 9/9

- R10 후속(9/9 14:00): t 제어기로 pooled positive cosine을 [0.85, 0.90]에 붙들어도 alignment가 0.299 → 0.303에 그쳐(STS 0.6901), 포화가 원인이 아니라 정렬 항의 형태가 문제임을 확인했다.
- 세 공간 평가: 같은 backbone forward에서 최종 임베딩, bottleneck(256d), head logits(8192d)의 STS-B를 동시에 잰다. r8 시드 42에서 0.7173/0.6946/0.6840이고 학습 내내 순서가 바뀌지 않았다. head 공간은 alignment가 더 좋은데도 uniformity가 나빠 STS가 낮다. 최종 임베딩으로 평가하는 선택의 사후 근거가 됐다.
- SimCSE 기준선 재현 스크립트(`ed1241c`)와 스터디 감독기 일반화(`f367670`, GPU 임계값·job 수 설정 가능 `45fc274`).
- flow-noise 분포 Optuna(9/9 15:29~21:02, 약 40 trial, 5차원: t 하한·폭·curriculum 시작비·warmup_frac·뷰 수). 상위 10개가 전부 t_max 0.77~0.88, 폭 0.37~0.60이었다. 기존 챔피언 U(0.35, 0.50)은 상한이 낮고 폭이 좁았다. 폭과 STS의 상관 +0.388. 결론은 t를 좁게 고정하지 말고 넓게 흩뿌리라는 것이다.

### 3.6 9/16 (실제 9/15~9/19)

**챔피언 확정 (9/15 11:32~12:34, `a6d285e`)**
- 상위 5개 trial을 2시드로 승격 검증했다. t35 U(0.392, 0.881)이 0.7333(0.7309/0.7357)으로 r8(0.7120)보다 +0.021이고, 5개 모두 시드 편차(≤0.005) 밖에서 이겼다. 이 시점의 7-task는 mean pooling에서 64.23(first_last 65.26)이다.
- 같은 예산(batch 32, 1500 step)에서 SimCSE는 0.6042이고 우리는 0.7333이다. SimCSE 원본 완주(dev 0.7980, avg7 76.29)에는 못 미친다. SimCSE는 alignment 0.221·uniformity -2.43, 우리는 alignment 0.297·uniformity -3.40이어서 남은 격차는 alignment다.

**R11~R13 (9/15, 후반 샤프닝과 뷰 구조)**
- R13-A 후반 teacher 샤프닝: 목표 엔트로피 제어기까지 만들어 KL(p_t‖p_s)을 24배 되살렸지만 alignment가 0.001 단위로도 움직이지 않았다. 챔피언 기준 10 trial 튜닝의 중앙값은 0.7328로 챔피언과 같고, 개입이 셀수록 나빴다(상관 -0.696). 개루프 샤프닝은 logit 스케일이 자라 목표 ΔH를 3.4~4.4배 초과했다. 설계 좌표는 τ가 아니라 H(p_t)다.
- R13-B pooling을 견디는 뷰: "iid 노이즈는 mean pooling에서 소멸한다"는 통념이 틀렸다(pooled 변화가 토큰 변화의 84%). 같은 pooled 난이도에서 cutoff만 iid보다 +0.019로 유의했고 상관 노이즈는 무효였다. 챔피언 기준 튜닝은 전부 미달(최대 0.7248).
- 사고: R13에서 r8의 붕괴 감시 기준값을 재사용해 챔피언 자신이 붕괴로 판정되어 23 trial이 모두 날아갔다. 기준값을 각 base의 plateau에서 재는 규칙으로 고쳤다(`3fdec7a`).

**R14~R16 (9/16)**
- R14 예산 스케일링: 에폭 순회 샘플러와 7-task 평가 스크립트를 추가했다(복원 추출은 7700 step에서 약 11% 중복). 가속 옵션(`--batch-views --tf32`) 재현 검증이 이전 서버에서 실패해(0.7309 → 0.7234) 이후 가속 없이 실행했다. 7700 step까지 연장하면 해로웠고, 4000 step 연장은 이득이었다(아래 9/23).
- R15 토큰 latent 회귀(data2vec식): STS 0.63에서 정체하고 effective rank도 220 → 225에 머물러 실패. teacher 자신의 hidden을 맞추는 목표가 사전학습 모델에서는 "BERT 그대로 있어라"는 앵커가 된 것으로 진단했다.
- R16 의미 보존 positive(역번역): 사용자 지시로 사전 등록·구현·산출물을 모두 삭제했다. R17(결합)도 성립하지 않아 중단.
- 서버 이전 준비(9/16): 임대 단일 GPU 서버로 옮기며 결과·체크포인트 이전 방법과 지침(CLAUDE.md, 메모 통합)을 기록했다.

**R18 iBOT식 토큰 프로토타입 CE (9/17~9/18, 새 서버 RTX 6000 Ada)**
- DINO head가 만드는 토큰별 분포를 목표로 쓰는 방식(R15 재설계). 사전 등록 후 5 arm × 2시드를 돌렸고 전부 동일 조건 대조군(STS-B dev 0.7465, STS7 66.09)보다 낮았다. 최고 λ 0.3도 0.7240/64.07이고 토큰 압력을 키울수록 단조로 나빠졌다. 판정은 F-18-2(토큰 수준 판별도 pooled alignment에 무력).
- 새 서버에서 챔피언을 다시 재면 0.7335로 이전 서버(0.7333)와 같다. 가속 옵션 영향은 +0.002로 시드 잡음 수준이라 여기서는 가속을 켰다(속도 206 → 121 ms/step).
- `paper_material.md`(9/16)로 논문 재료를 정리했다. 215개 run, 229개 Optuna trial을 근거로 긍정 결과 3개(하락 소거, 증강 분포·스케줄이 이득의 원천, 분포 통계량 정규화), 사전 등록된 부정 결과 4개, 방법론 기여, 한계(SimCSE 완주 예산 미달, BERT 단일 백본)를 구분했다.

### 3.7 9/23 (실제 9/20)

- R18 광역 튜닝(50 trial): 이득은 iBOT가 아니라 챔피언에서 이어받은 핵심 축에서 나왔다. `cov_iso_lambda` 5.87 → 약 1.0, `teacher_temp` 0.1348 → 0.15~0.17, `head_lr` 5.8e-4 → 1.2e-3 이상. iBOT λ와 마스크 비율은 하한으로 수렴했다.
- 예산: 같은 챔피언 config를 1500 → 4000 step으로 늘리면 STS-B dev +0.013, STS7 +2.5(0.7465 / 66.09). 이후 기준 예산은 4000 step이다. 튜닝 최고는 t42 STS-B 0.7529, t37 STS7 68.34로 모두 1시드(미검증).
- 방법론: STS-B dev와 STS7이 상위권에서 어긋난다(Spearman +0.89지만 순위차 5 이상이 50개 중 19개). 튜닝은 STS-B로 하고 상위 체크포인트의 STS7을 따로 기록하기로 했다. Optuna 후반이 한 범주 조합으로 몰려 두 범주 축은 서로 교락되므로 범주 비교는 판정에 쓰지 않는다.
- 상태 정리 커밋(`b4d0386`, `eed56a1`): CLAUDE.md에 현재 상태, 기각된 가설 목록, 운영 원칙(코드 스냅샷에서 장시간 실행, worktree venv 주의 등)을 정리했다.

### 3.8 9/30 (실제 9/27~9/28)

- R19 SimCSE InfoNCE의 유사도 행렬을 gram 변환(exp → Sinkhorn-Knopp → top-5 특이값 제거)으로 교체: 사전 등록 후 4000 step × 2시드에서 STS-B dev 0.7009 vs 대조군 0.7848, STS7 63.54 vs 74.01. alignment는 절반으로 줄지만 uniformity가 무너지고 step 500 이후 하락해 기각했다. 이 과정에서 SimCSE 기준선을 원본 저장소와 대조해 weight decay(0.0), grad clip(1.0), BERT 자체 pooler 제거, MLP 초기화 N(0, 0.02), 1 epoch step 수를 원본에 맞췄다.
- L_iso ablation(9/27 23:06~9/28 02:18, 시드 42/43): 같은 r12 t35 설정에서 정규화를 껐을 때 STS7 평균이 다음과 같다.

| 조건 | 평균 | 시드별 |
|---|---|---|
| BERT 학습 전 | 52.64 | |
| 노이즈 뷰만 | 60.06 | 60.36 / 59.77 |
| 노이즈 뷰 + L_iso | 64.23 | 63.45 / 65.01 |

### 3.9 10/21 (실제 10/21~10/22)

R14~R19 사이클을 마치고 이 공용 서버에서 작업을 재개했다. 이 날부터 Codex 세션 기록이 남아 있다.

- 사용자 요청으로 모든 브랜치를 살펴 프로젝트를 다시 파악한 뒤, 발표문용 그래프(그림 1~3)의 색·디자인을 다듬고 값을 발표문 기준으로 맞췄다.
- 그림 3에서 FlowDINO 곡선이 거의 움직이지 않는 것을 의심해(사용자 질문) 학습 전 구간을 촘촘하게 다시 측정하기로 했다. FlowDINO(R18 대조군 설정, 4000 update)와 SimCSE(원본 논문 시기 구현, 15,401 update 일정 중 7,700 update에서 중단)를 시드 42/43으로 재실행했다. 평가 간격은 100 step까지 10, 500까지 25, 이후 50이고, 첫 21 step은 매 step 재측정해 일치(허용 1e-6)할 때만 합쳤다.
- 결과(2시드 평균): FlowDINO는 최종 STS-B dev 0.7346(alignment 0.268, uniformity -3.25, effective rank 316), 피크 0.7375(step 약 2951). SimCSE는 최종 0.7938, 피크 0.7954(step 약 7451)이다. 두 모델의 pooling과 예산이 다르므로 같은 조건 비교가 아니다.
- 10/22: SimCSE가 제 성능을 내는 데 필요한 샘플 수와 FlowDINO 4000 step이 본 샘플 수의 비율을 물어 확인했다.

### 3.10 10/28 (실제 10/28~10/29)

- 운영: 프로젝트 GPU 사용 규약 확인, 온라인 저장소 변경사항 중 가져올 것 점검과 반영, 로컬에만 있던 수정 정리(연구에 유의미한 것만 남기고 임시 결과 추출 코드는 복구), 미푸시 브랜치 전체 푸시, 개인 보고서 gitignore 처리와 이미 커밋된 PDF 제거, SSH 오류 해결 후 푸시.
- 첫 실험 `exp/coviso-component-relaxation`: 공분산 등방성 정규화 완화와 구성 항 분리(mean/cov 가중치 독립). 처음에는 수동 성분 매트릭스로 구현했으나 사용자 판단으로 "깔끔하게 Optuna로 최적화"하는 방향으로 바꿨고, 두 값만이 아니라 주요 하이퍼파라미터 19개를 함께 탐색하기로 했다.
- 19축 공동 Optuna(10/28 16:15~10/29 03:48): 40 attempted(완주 26, pruned 14), 시드 42. 상위 trial을 시드 42/43/44로 재검증했다.
  - 3시드 STS-B dev best: 대조군(R18) 0.7389 vs 선택 trial 13 0.7390(Δ +0.0001). 사전 등록 규칙상 판정불가.
  - 선택 후 동결하고 test를 열었을 때 STS7 best 평균은 대조군 65.69, trial 13 67.10(+1.41)이다. dev는 동률인데 test는 앞선 결과이고, 이 trial이 이후 어휘 prototype 실험의 기준선(C0)이 된다.
- 코드 리팩토링: 소스·실행 Python 5,757줄 → 2,507줄, 파일 63개 삭제, 테스트 114개 → 삭제 기능분을 제외한 59개. 변경 전 코드를 독립 checkout에서 실행해 60 step 동안 활성화·gradient 해시·EMA 상태·난수 상태·스케줄 전체가 bit-identical임을 확인했다(`docs/refactor-20261028.md`). 사용자 요청으로 테스트 파일의 쓸모도 따로 점검했다.

### 3.11 11/4 (실제 10/30~11/5)

세 개의 연속 실험이다. 모두 4000 step, 조건당 Optuna 20 trial, 상위 3개를 새 시드 101/102/103으로 재학습해 선택하고, 선택을 동결한 뒤 768d STS7을 평가했다. 기준선(FlowDINO)은 이미 튜닝되어 있으므로 재탐색하지 않았다.

**실험 1: bottleneck 코사인 보조 손실 → bottleneck 코사인 + iso (11/4)**
- 처음 요청은 256d bottleneck에서 깨끗한 뷰와 노이즈 뷰의 방향을 맞추는 코사인 손실이었다(`exp/bottleneck-cosine-paired-optuna`). 진행 중 사용자가 "bottleneck에도 iso loss를 넣는 식으로 다시 하라"고 지시해 코사인 단독 탐색은 중단하고(보고서 상태 failed) cosine + iso256 실험으로 바꿨다.
- 결과(3시드 평균 768d STS7 best): 기준선 65.816, cosine + iso256 64.366(-1.450, 세 시드 모두 하락). H1(개선) 기각, H2(iso256 추가 효과) 판정불가(+0.162), H3(cosine 추가 효과) 성립(+1.98). 단 H3은 iso256과 하이퍼파라미터를 고정한 조건부 효과다.

**실험 2: 직접 256d DINO + iso (11/5)**
- 사용자가 의도를 바로잡았다. 첫 실험은 bottleneck에 cos·iso를 거는 것, 이번 실험은 bottleneck 이후 공간을 아예 쓰지 않고 256d에서 DINO(centering·sharpening 포함)와 iso만 거는 것이다(`exp/bottleneck-dino256-optuna`). 또 새 구조는 반드시 튜닝해서 검증해야 한다는 원칙을 사용자가 명시했다.
- 결과: 768d STS7 65.816 → 64.049(-1.767, 세 시드 모두 하락)로 기각. 256d STS7은 58.155 → 60.355(+2.20)로 올랐다. 병목 표현이 좋아져도 768d 임베딩은 좋아지지 않았다.

**손실 동역학 분석 (11/5, `LOSS_DYNAMICS.md`)**
- 직접 256d 조건은 선택 run에서 붕괴하지 않았다. 제약을 거는 공간이 768d에서 MLP 뒤 공간으로 옮겨간 것이 768d 개선이 없는 가장 유력한 구조적 해석이다.
- 일부 나쁜 trial은 uniform collapse가 아니라 teacher가 거의 one-hot으로 과확신해 student KL·gradient norm·clipping이 커지며 STS가 악화되는 별개의 동역학이었다.
- 손실 값의 크기로 영향력을 판단할 수 없다(직접 256d에서 mean loss 기여는 CE의 0.8%이지만 MLP gradient norm은 CE의 1.93배).
- 이 사이 11/2~11/3에 작업 환경(저장소 연결, 로그인)을 정비했다.

### 3.12 11/11 (실제 11/10~11/17)

**11/10: clean EMA 공동 튜닝 → 논문 그림 → 약한 학생 뷰 → 문맥 실험**
- 지금까지 STS7 최고 run을 확인한 뒤, 기존 FlowDINO에 mean/cov 가중치 분리와 teacher 완전 clean EMA(teacher의 word embedding까지 자체 EMA)를 적용해 Optuna 20 trial을 요청했다(`exp/flowdino-full-clean-ema`, 19축). GPU 2개를 사용했다. 8 trial 완주 후 사용자가 "논문은 현재 최고 run으로 쓰겠다"며 탐색을 충분하다고 판단해 중단했다. 최고는 trial 1(R18 설정 + clean EMA)의 STS-B dev 0.7509(시드 42, 1시드)다.
- 논문·포스터 그림: reference의 두 표에서 ours 수치만 이번 run으로 바꿔 막대그래프, 원본 표 형식 Figure 2, A1 포스터 절반 너비에 맞춘 Figure 3(글꼴 비율, 화살표 기울기)을 제작했다.
- 해석 질문 정리: head 정렬성이 가장 좋고 bottleneck, mean pooled 순인 이유, alignment를 핵심 지표로 쓴 이유(의미 관계가 파괴되지 않았다는 확인 역할)를 정리했다.
- 약한 학생 뷰 실험(학생 뷰 1개만 약한 노이즈 + 기존 강한 뷰 2개, `06f465d`): 완주 4 trial의 dev best가 0.699/0.657/0.642/0.690으로 clean EMA 대조(0.75)보다 낮았다. 사용자가 문맥 실험을 우선하겠다며 중단했다.
- 저장소 정책: `docs/`와 README를 제외한 MD 파일은 온라인에 올리지 않기로 했고, README를 연구 핵심만 담도록 다시 썼다(GPU 규약 등 서버 전용 내용 제외, `52a2e88`).
- TensorBoard: 튜닝 trial 표시와 불필요한 로그 보관 정리, 필수 지표(STS, uniformity, alignment)만 남기도록 개편하고 보관 스크립트를 만들었다(11/15 `14db227`). 11/16에는 ngrok 고정 주소로 어디서든 열람하도록 설정했다.

**11/10~11/11: 문맥 비대칭 자기증류 (`exp/context-asymmetric-distillation`)**
- 사용자 아이디어: 서로 이어지는 문장은 의미 관계가 확실하므로, 앞뒤 문장에는 약한 노이즈, 가운데 문장에는 강한 노이즈를 걸면 attention의 문맥 이해가 발현될 수 있다. 사용자가 현재 학습의 동시 선택 뷰 문장이 서로 연속된 문장인지 물은 뒤(11/10 19:18) 이 실험을 지시했다.
- 설계: Wikipedia(20231101.en 첫 shard의 20,000문서)에서 같은 문단의 연속 3문장(이웃-B-이웃)을 만들었다. teacher는 깨끗한 B 문장만, 학생은 solo B 2뷰 + 문맥 1뷰, 내용 토큰만 pooling. arm A(문맥 없음), arm B(실제 이웃), arm C(다른 문서의 무관한 문맥)를 같은 원문·난수·데이터 순서로 비교하고 인접성은 corpus 원문 위치로 증명한다. 핵심 비교는 B−C다.
- 결과: 12개 조합에서 B−C 평균이 +0.03pp(조합별 -1.1~+0.9)로 사실상 0이고, A(문맥 없음)가 12개 중 10개에서 B·C보다 높았다. 확인 단계(A t8 s103) 오류로 보고서 상태는 failed지만 B−C ≈ 0이라는 결론은 확정이었다.

**11/11~11/16: 문맥을 읽는 teacher (local→global, `ecacdd0`)**
- 사용자가 11/11에 "세 문장이 아니라 다섯 문장 단위로, 원본 DINO의 crop 방식에 가깝게" 다시 해 보자고 했고, 11/15에 "5~7문장을 확실히 보게"로 확정했다. B 토큰만 pooling하는 방식이다. teacher가 창 안의 B를 읽고 B 토큰만 pooling하고, 학생은 모든 arm에서 solo noisy B다.
- 사용자가 "B, C도 Optuna로 탐색해야 공정하다"고 지시해 각 arm을 동일 예산의 독립 Optuna로 튜닝했다(3축 tuned 설계). 문맥 teacher가 초반에만 오르고 무너지는 원인을 분석하라고 한 뒤(11/16) 샤프닝·iso 손실 강도가 튜닝되었는지 물었고, 이를 반영해 전체 축 탐색으로 확장했다. 3축 설계는 완료되었으나 모두 기각(teacher 균등 붕괴).
- 20축 전체 공동 탐색(`--design full`)은 40 중 15 trial에서 사용자가 "가망이 없는 것 같다"며 중단(11/16 21:19). B의 late dev 최고 70.78(trial 13), C 67.92로 판정은 내리지 않았다.
- 11/15에는 저장소가 난잡하다는 사용자 요청으로 브랜치를 정리했다. 폐기 브랜치는 `archive/*` 태그로 보존하고 원격 브랜치를 삭제했으며, 최근 실험 결과는 하나의 브랜치에 남아 있는지 확인했다.

**11/16~11/17: 어휘 prototype DINO (`exp/vocab-prototype-dino`)**
- 계기: 11/16 사용자가 "context 쪽 실험을 포함해 STS·MTEB를 높일 새롭고 참신한 방법론"을 요구했다(임베딩·이미지 도메인 방법은 많이 시도했다는 전제). 11/17에는 MASK prompt 방식이 PromptBERT와 같아 연구의 차별성이 없다는 이유로 제외했다. 21:30에 어휘 prototype DINO 실험 요청서를 지시했다.
- 사전 등록(11/16): DINO head의 무작위 prototype 8192개를 사전학습 MLM head(30,522 단어)로 교체하면 768d STS가 오르는가, 오른다면 원인이 prototype 방향인지 MLM head의 학습된 지식인지. pooling은 mean + L2로 고정. 조건은 C0(t13 기준선, 재학습 없음), C1(단어 head 학습), C2(단어 head 동결), C3(단어 임베딩 k-means 8192 + 무작위 transform 대조군)이다.
- 실행: Phase 0 정합성(학습 0 step) 통과, 탐색 120 attempted(완주 58), 확인 18회, STS7 24회, 모두 exit 0. 결과(3시드 평균, STS7 raw best): C0 67.10, C1 69.00, C2 69.15, C3 64.17.

| 판정 | 결과 |
|---|---|
| P1 단어 head가 C0보다 높다 | 성립(C1 − C0 +1.90pp) |
| P3 MLM head의 학습된 지식이 핵심 | 성립(C3가 C1보다 -4.84pp, k-means는 C0보다도 낮음) |
| P4 head 학습이 필요하다 | 기각(동결 C2가 오히려 높음) |
| P5 노이즈와의 상호작용 | 판정불가(선택 설정이 거의 노이즈 없음) |

- 한계: 이득은 초반 체크포인트(step 250~1250)에 있고 last에서는 C1 66.74, C2 63.24로 C0(67.04)보다 낮다. 이 방법은 짧은 학습 + dev 조기 선택에서만 C0을 넘는다.

**11/17: 후반 하락 원인과 스케줄 튜닝 (`late_drop`)**
- 사용자 제안: 후반 하락의 핵심 원인(샤프닝, centering, DINO 손실, cov 손실)을 파악해 스케줄링 튜닝으로 해결한다.
- Phase A(18 run, step 1000부터 한 요인만 변경): 원인은 teacher sharpening(회복률 +0.68~+0.99)과 EMA teacher의 student 추적(teacher 동결 +0.65~+0.91)이다. centering, cov/mean 손실, 노이즈 강도는 원인이 아니었다.
- Phase B(조건당 40 trial, late dev 목적함수, 새 시드 101/102/103 확인): 선택된 설정은 C1 trial 30(step 1450 완화 + step 3694 teacher 동결), C2 trial 35(step 773 teacher 동결). last STS7 평균은 C0 67.10, C1 69.11(+2.01pp), C2 69.31(+2.22pp)이며 best와 last 차이가 0.2~0.25pp로 줄었다. 스케줄을 끄면 C1 67.44, C2 65.67로 떨어진다.
- 사용자 요청으로 동결 전 일부 test를 미리 열람했고 이를 `pre_freeze_test_seen.json`에 공개 기록했다. 선택 규칙은 바꾸지 않았다. 사용자는 17일 저녁 시간이 급해 GPU 2개 제한을 한시적으로 풀어도 좋다고 허락했다.
- 문맥 단어 분포 v1 실험(`context_word`)은 코드·설계가 의도와 어긋나 있어(dev best 선택, R만 튜닝) 8/10 후보에서 중단하고, 사전 등록을 고친 v2(`exp/context-word-v2`)로 재시작했다. v2 결과는 아래 11/18~11/19 항목에 있다.
- Codex 세션(11/17): 학습 없는 CPU probe로 이웃 문장 평균 target의 품질을 확인하고, "entry 성능 향상안"을 문서화했다.

### 3.13 11/25 (컨퍼런스, 실제 11/18~12/9)

11/25 컨퍼런스 이후에도 연구를 이어갔다. 아래는 모두 11/25 항목으로 묶었고 실제 날짜를 적었다.

**11/18~11/19: 문맥 단어 분포 v2와 후반 스케줄 결합**
- v2(사전 등록: dev best가 아니라 후반 dev로 선택, R/A를 독립 튜닝, U는 R과 짝 대조군, `sharpen_off_step` 탐색): 10 round 탐색 후 3시드 확인에서 STS7 last가 A(문맥 없음) 68.35, U 68.34, R 69.00이었다. H1(R−U +0.65pp), H2(R−A +0.65pp), H3(후반까지 지속 개선) 모두 성립했다. 다만 사용자는 R의 69.00이 late drop 결과(C2 69.31)에 조금 못 미친다고 보았다(코퍼스·시드가 달라 직접 비교는 아님).
- 사용자가 후반 스케줄 쪽에 문맥을 적용하고 모든 변수를 제대로 튜닝해 달라고 요청(11/18 22:34, 11/19 12:44)해 C2 기준 24 trial Optuna를 수행했다(`late_context_c2`). 선택 trial 8(α 0.061)의 3시드 STS7 last: 실제 문맥 69.06, 문맥 없음 69.06, 다른 문서 문맥 68.54. 실제 문맥 − 문맥 없음 = +0.000, 실제 − 다른 문서 = +0.52로, 문맥 단어 target은 후반 스케줄 위에서 추가 이득이 없었다.
- 11/18: 최고 run의 STS7, alignment, uniformity, effective rank, bottleneck·head 공간 지표를 정리했다(`bf13ddc`, `a01f1c4`). 어휘 prototype head에서는 bottleneck이 MLM transform 출력(768d)이어서 기존 256d가 아니라는 점도 확인했다.
- 11/21 GitHub 인증 상태를 확인했고, 11/23 저장소 이름을 `FlowDINO-SSL-in-NLP`로 변경했다.

**11/25~11/27: SentEval·MTEB 외부 평가 (`senteval_mteb/RESULTS.md`)**
- 사용자 요청으로 SimCSE repo와 SentEval repo 절차를 따르는 `scripts/eval_senteval.py`와 MTEB(군집화 4, 쌍 분류 3) `scripts/eval_mteb.py`를 만들었다. 공식 SimCSE의 STS가 논문과 소수점 둘째 자리까지 같음(평균 76.25)을 먼저 확인했다.
- 평가 대상은 C2(현재 최선), C1, SimCSE 재현(STS-B dev 선택 체크포인트), dense FlowDINO다. SimCSE last 체크포인트는 사용자 결정으로 제외했다. 11/25 22:43 사용자가 C2 평가를 최우선으로 두라고 지시해 다른 세션 작업을 내릴 수 있도록 허용했다. GPU 규약에는 "유휴 GPU 4개 이상이면 3개 이상 동시 사용 허용" 조항을 추가했다(`e8e671c`).

| 모델 | SentEval STS | 전이 평균 | MTEB 군집화 | MTEB 쌍 분류 |
|---|---|---|---|---|
| C2 (3시드) | 69.42 | 84.79 | 36.02 | 64.21 |
| C1 (3시드) | 69.28 | 84.25 | 37.03 | 64.84 |
| SimCSE 재현 (2시드) | 73.66 | 85.38 | 33.51 | 73.64 |
| dense FlowDINO (2시드) | 65.66 | 81.55 | 34.08 | 56.98 |

- C2는 군집화에서 SimCSE보다 +2.51 앞서고 쌍 분류에서 -9.43 뒤진다. 사용자는 C2보다 C1이 마음에 든다며 C1도 평가를 요청했고(11/26 22:22) 11/27에 추가했다.
- STS 오차 진단(11/26, `sts_error_analysis/RESULTS.md`, `b2277ce`): STS 쌍을 "teacher 상위 prototype이 같은 쌍/다른 쌍"으로 나눠 SimCSE와 비교했다. C2는 같은 prototype의 쌍을 더 비슷하게, 다른 prototype의 쌍을 덜 비슷하게 본다. 군집 안쪽 세부 차이는 압축하고 군집 경계를 넘는 패러프레이즈는 떼어 놓는다. MTEB에서 군집화는 앞서고 쌍 분류는 뒤지는 결과와 같은 방향이다.

**11/27~12/2: 대표 단어 지배를 줄이려는 시도**
- Teacher target shaping(11/27): 목표 엔트로피 제어기로 teacher를 부드럽게 하면 대표 단어 지배가 단조롭게 줄지만, 기준보다 날카롭게 해도 부드럽게 해도 C1/C2 모두 STS가 내려갔다. 서브워드 prototype 마스크만 C2에서 +0.45(시드 101 한 개).
- Sinkhorn-Knopp + 마스크 + 큐 + 열 사전분포(12/1~12/2, 3시드): 모든 SK 조건이 base보다 낮았다(STS7 C2 -0.77~-2.76). 허브 점유율은 줄었지만 STS가 내려갔다. 마스크만 C2에서 late dev +0.38, STS7 +0.52로 세 시드 모두 개선, C1은 STS7만 올랐다.
- 서브워드만 마스크(12/1~12/2): C2 STS7 69.68(base +0.36)로 전체 마스크 효과(+0.52)의 대부분이 서브워드 제거에서 나왔다. C1은 효과 없음. MTEB에서는 군집화 이득이 서브워드 밖의 범주에서 왔다(C2 전체 마스크 군집화 +1.52 vs 서브워드만 +0.42).
- 유효 단어 수 목표 teacher 온도(12/1~12/2, 시드 101): 유효 단어 수를 키울수록 late dev와 batch_KL이 내려가 3시드 확인 후보가 없었다.
- GPU: 12/1 유휴 GPU 3개 상태에서 사용자 허가를 받아 동시 4개 한도로 실행했다.

**12/1~12/3: 자기 복원 가능 증강 (SRA, `exp/self-recoverable-aug`)**
- 증강까지 모델이 스스로 만드는 완전한 자기지도가 가능한지 확인하는 실험이다. EMA teacher가 바꿀 위치(복원하기 쉬운 곳)와 치환 단어를 정한다. 기존 연구 조사(관련 연구 문서 `related_work.md`)와 구현, 사전 등록, 3시드 실험을 12/1 오후부터 12/3까지 진행했다.
- 결과(3시드 평균 STS7 last): A0 flow noise 69.11, S1 recoverable + self 70.16, S3 recoverable + 고정 외부 BERT 증강자 70.49, S5 recoverable + self + flow noise 70.77(best 71.52), S2 random 68.22, S4 surprising 66.17.
- 사전 등록 예측 P1~P6 모두 기준상 성립했다. 위치 규칙(recoverable > random > surprising)이 효과의 원인이고 "증강자가 자기 자신"인 것은 이득이 아니다. self 증강자는 MLM 능력을 잃어(top-1 57% → 26%) 고정 증강자(S3)가 근소하게 더 좋다. 단 P4는 경계이고 P5는 해석에 제약이 있다. 학습 목적을 DINO 하나로 하는 self 증강의 한계다.
- 12/1 22:05와 12/2 15:25에 정리·푸시했다.

**12/2: 외부 평가 확대와 Table 1 빈칸**
- 각 모델(SRA 포함)의 MTEB·SentEval 측정을 걸어 두었다(`senteval_sra`, `mteb_sra` 등).
- 논문 Table 1의 빈 두 칸 측정(12/2, `table1_blank_20261202`): `r5d_bert`(자기증류)와 `r7_bert_coviso_optuna_t35`(L_iso)를 1500 step 시드 42/43으로 재학습하고 STS-B dev 재현을 확인한 뒤 7-task를 측정했다. BERT 학습 전 52.6, 자기증류 55.7(55.82/55.63), L_iso 61.9(61.80/62.04)이다.
- 모델 구조(BERT → mean pooling → head)와 softmax, iso loss의 입력·문장 수에 관한 질문도 정리했다.

**12/4: 단어 prototype 이전 최고 모델의 외부 평가**
- 논문 서술을 위해 단어 prototype 이전 최고였던 t13(3시드)과 full clean EMA t1(1시드)의 SentEval·MTEB를 측정했다(작업 8개 모두 exit 0, 스냅샷 `results/experiments/pre_vocab_eval_20261204`). t13은 SentEval STS 67.07 ± 0.26, 전이 81.83, MTEB 군집화 32.31, 쌍 분류 61.97이다. t13의 군집화는 SimCSE 재현(33.51)과 dense FlowDINO(34.08)보다 낮아, 군집화 우위가 FlowDINO 계열 공통이 아니라 어휘 prototype의 효과임을 확인했다. 해당 표 문서(`docs/experiments/senteval_mteb/PRE_VOCAB.md`)는 이 기록 작성 시점에 아직 커밋되지 않은 작업 파일이다.

**12/8~12/9**
- 프로젝트 용량 정리(12/8): 삭제 항목별 영향 확인 후 정리 내용을 `results/experiments/disk_cleanup_20261208`에 기록했다.
- 12/9: 이 기록 문서를 작성했다.

## 4. 성능 추이

STS7 평균(×100)이 서로 다른 백본·예산·체크포인트 기준이라는 점에 유의해서 읽을 것.

| 시점 | 모델/설정 | STS7 | 비고 |
|---|---|---|---|
| 8/26 | ModernBERT R1b | 51.0 | 첫 매트릭스 최고 |
| 9/28 | BERT 학습 전 | 52.6 | |
| 12/2 | 자기증류(L_iso 없음) | 55.7 | Table 1 |
| 9/28 | 노이즈 뷰만 | 60.06 | 1500 step |
| 12/2 | + L_iso(r7 t35) | 61.9 | Table 1 |
| 9/16 | 챔피언 r12 t35 | 64.23 | 1500 step, mean pooling |
| 9/18 | R18 대조군(4000 step) | 66.09 | 새 서버, 2시드 |
| 10/29 | 19축 공동 Optuna trial 13 | 67.10 | 3시드 best, 대조군 65.69 |
| 11/17 | 어휘 prototype C1/C2 + 후반 스케줄 | 69.11 / 69.31 | 3시드 last |
| 12/1 | C2 + 서브워드 마스크 | 69.68 | 3시드 last |
| 12/3 | SRA S5 | 70.77 | 3시드 last, best 71.52 |
| 참고 | SimCSE 공식 / 하네스 재현 | 76.29 / 73.78 | 재현은 절반 학습 |

현재까지의 결론을 한 줄로 줄이면 다음과 같다. 이득의 원천은 노이즈 분포, 스케줄 길이, 어휘 prototype과 후반 안정화, 증강 위치 규칙이었고, 손실항 추가(KoLeo, 정렬 항, 토큰 목표, bottleneck 보조 손실)와 문맥 정보는 효과가 없거나 해로웠다. SimCSE와의 남은 격차는 alignment에 있고, 외부 평가에서는 군집화가 앞서고 쌍 분류가 크게 뒤진다.

## 5. 브랜치와 문서 위치

| 대상 | 위치 |
|---|---|
| 방법 명세 | `METHOD.md` |
| 완료 실험 문서(이 브랜치) | `docs/experiments/*`(coviso_relax, bottleneck_*, full_ema_joint, weak_student_view, context_distill, context_teacher, senteval_mteb, sts_error_analysis) |
| 어휘 prototype, 후반 하락, target shaping, Sinkhorn, 서브워드 마스크, 유효 단어 수 | 원격 `exp/vocab-prototype-dino`, `exp/self-recoverable-aug`의 `docs/experiments/` |
| 문맥 단어 분포 v2 | 로컬 `exp/context-word-v2`(원격에 푸시되지 않음) |
| SRA | 원격 `exp/self-recoverable-aug`의 `docs/experiments/self_aug/` |
| R9~R19, 초기 이력 | `archive/*` 태그 |
| 원본 수치·로그·체크포인트 | `results/`(Git 비추적, 서버 로컬) |

## 6. 운영 메모

- GPU 사용 규약은 `GPU_POLICY.md`이고 학습·평가는 `scripts/gpu_guard.py`를 거친다. 계정 전체 최대 2프로세스, 다른 사용자가 쓰는 GPU 사용 금지(지정 사용자 점유 GPU는 예외 없이 제외), 유휴 GPU 4개 이상이면 초과 허용(11/25 추가).
- 사전 등록: 예측과 판정 규칙을 실행 전에 문서에 고정하고, 선택은 dev로 하고 동결한 뒤에만 test를 열었다. 예외(11/17 동결 전 열람)는 문서에 공개했다.
- 시드 규칙: 단일 시드 결론 금지, 탐색은 시드 42, 확인은 새 시드 101/102/103(또는 42/43/44).
- 장시간 실행은 불변 소스 스냅샷에서 `setsid nohup`으로 한다. 커밋 메시지는 영어 Conventional Commits를 따른다.

## 부록. 커밋 목록 (공식일자별)

전 브랜치와 `archive/*` 태그의 커밋을 공식일자에 배정한 목록이다(자동 체크포인트 커밋 제외, 날짜와 제목이 같은 중복 커밋은 하나만 표시). 8/19는 해당 커밋이 없다. 괄호의 해시는 `git show`로 열람할 수 있다.


### 8/26 (21개)

- 08-25 `0ad231c` feat: R1b/c, R2, R3, R4 config + CLI seed override, 매트릭스 실행 (5단계)
- 08-25 `2d3fb50` feat: prepare_data.py + wiki1m 통계 파이프라인 (1단계)
- 08-25 `32f7958` feat: 학습 루프 + R1a 스모크 통과 (4단계)
- 08-25 `57ed78c` feat: FlowNoiseAug + 테스트 5개 (2단계)
- 08-25 `6237aae` feat: DINOLoss/velocity_loss + 테스트 6개 (3단계)
- 08-25 `75057fd` chore: uv.lock 추가 (재현성)
- 08-25 `81d4eab` docs: METHOD.md/CLAUDE.md 스펙 확정 (질문 a~f 반영, 데이터 wiki1m 변경)
- 08-25 `9b83e88` feat: 체크포인트 저장 + 최종 7-task 평가/길이 probing/집계 (6단계)
- 08-25 `b57871f` docs: 참고 자료 PDF 추가 (중간보고서, 중간발표, 교수님 보고서, 8.18 메모)
- 08-25 `e2cb34e` docs: 매트릭스 최종 집계 results/summary.md (6단계)
- 08-26 `053321b` chore: untrack referecne_files/ (personal docs unrelated to codebase)
- 08-26 `0b60fee` refactor: run별 로그 폴더로 정리 (results/logs/<run_name>/train.log)
- 08-26 `4b6ef79` feat: plot_logs.py에 BERT 전용 비교 그래프 추가
- 08-26 `70078da` chore: untrack CLAUDE.md, METHOD.md, results/ (internal docs and run outputs)
- 08-26 `7792811` feat: R5 개선점(teacher_temp/momentum 스케줄) BERT에 포팅 + 결합 config
- 08-26 `81442a2` feat: BERT lr sweep 결과 + warmup 연장 재시도
- 08-26 `a3d4327` feat: BERT 백본 비교 실험 + 붕괴 진단, LR sweep (backbone-bert-base)
- 08-26 `a454604` feat: R5 시리즈 - marginal usage entropy + teacher_temp/momentum 스케줄
- 08-26 `ca969ea` feat: 진단 로깅 확장 (Part B)
- 08-26 `e3aaf33` analysis: 체크포인트 소급 분석 (Part A)
- 08-26 `e941db3` exp: r2/r5d 진단 재실행 + analysis_v2 (Part C)

### 9/2 (21개)

- 09-02 `0ed0a53` fix: Part A uniformity 계산이 무작위 쌍이 아니라 STS 쌍끼리만 사용하던 버그
- 09-02 `12469b0` fix: rescore_checkpoints.py --skip-grid to avoid redundant 61-checkpoint resweep
- 09-02 `1f31b97` feat: Optuna 하이퍼파라미터 탐색 인프라 (scripts/tune.py)
- 09-02 `2788e71` chore: plot_logs.py를 main과 동기화 (align-uniform 궤적 플로팅 포함)
- 09-02 `3d481df` feat: BERT 백본을 이 브랜치로 포팅 + uniform_push BERT 버전
- 09-02 `59e839f` feat: add BERT confirmation configs for tuned uniform_push and R5+uniform_push combo
- 09-02 `5b6584c` feat: alignment/uniformity를 모든 run의 상시 평가 지표로 추가 (BERT 브랜치)
- 09-02 `6747489` feat: add KoLeo regularization (causal test vs eval-time postprocessing)
- 09-02 `6c969a5` feat: TensorBoard 로깅 추가 + 기존 로그 소급 변환
- 09-02 `8753111` feat: add tb_recent.sh to hide stale runs from TensorBoard's initial view
- 09-02 `8dfbc40` feat: group TensorBoard runs by timestamp + log Optuna trials to HPARAMS tab
- 09-02 `9ca5ab6` feat: BERT head-lr split experiment configs (r5d_bert_lrsplit a/b)
- 09-02 `9ef4c5c` feat: uniform_push centering 구현 (팀원 제안, centering-uniform-push 브랜치)
- 09-02 `a58b551` Merge branch 'centering-uniform-push' of github.com:gs25058/DINO-in-NLP-flow-matching-noise-exp- into centering-uniform-push
- 09-02 `ab9ca69` feat: alignment/uniformity를 모든 run의 상시 평가 지표로 추가
- 09-02 `b3b5275` chore: BERT 전용 빠른 alignment/uniformity 재계산 스크립트
- 09-02 `bce59de` feat: add KoLeo loss and improve logging and hyperparameter tuning
- 09-02 `be2d24b` feat: embedding-space uniformity push for teacher (alternative to logit-space)
- 09-02 `c8f995b` feat: param group optimizer (head lr 분리, LN/bias wd 제외) + grad clip
- 09-02 `d46bec3` feat: eval 후처리(center/PC 제거, first-last pooling) + 전 체크포인트 소급 재채점
- 09-03 `6dd99ad` Merge pull request #1 from gs25058/centering-uniform-push

### 9/8 (10개)

- 09-06 `5b0941c` chore: archive finished experiment configs locally and drop them from the repo
- 09-06 `c0be961` feat: make teacher_temp/momentum schedules tunable in shape and duration
- 09-06 `d3f9415` feat: add cov_iso regularizer, koleo decay schedule, and schedule search space
- 09-07 `e825446` feat: promote tuned teacher_temp/momentum/LR schedule to a config
- 09-08 `0c1f148` fix: restore configs/base.yaml required by src.evaluate
- 09-08 `3cb2272` index on r7-cov-iso: 83bd58d docs: add README with clone-to-run instructions
- 09-08 `40f04de` untracked files on r7-cov-iso: 83bd58d docs: add README with clone-to-run instructions
- 09-08 `83bd58d` docs: add README with clone-to-run instructions
- 09-08 `f84f3ac` chore: declare directly imported dependencies and drop unused ones
- 09-08 `fae01b2` On r7-cov-iso: r9-nbr-cancelled-20260908-1554

### 9/9 (10개)

- 09-09 `09dfe9d` Merge branch 'main' of github.com:gs25058/DINO-in-NLP-flow-matching-noise-exp- into main
- 09-09 `15a1a63` feat: evaluate STS-B in the DINO head spaces alongside the final embedding
- 09-09 `409b024` chore: ignore a symlinked data directory as well as a real one
- 09-09 `45fc274` feat: make study GPU thresholds and job count configurable
- 09-09 `8556bd1` feat: add BYOL-style pooled alignment and a noise difficulty controller (R10)
- 09-09 `9b21fba` wip: snapshot all uncommitted experiment work before restructuring
- 09-09 `ab0bcdf` chore: ignore local checkpoints_archive directory
- 09-09 `c5b26fc` feat: add periodic DINO head reinitialization (R9)
- 09-09 `ed1241c` feat: add SimCSE baseline reproduction and comparison scripts
- 09-09 `f367670` feat: add flow-noise search space and generalize the study supervisor

### 9/16 (34개)

- 09-15 `23a18a0` feat: add the R13 runner and record the matrix results
- 09-15 `3fdec7a` fix: key the collapse guard to its own base and score collapsed trials
- 09-15 `93a1f6d` feat: tune each R13 hypothesis on the current champion
- 09-15 `a6d285e` feat: promote the top flow-noise trials and add their two-seed validation
- 09-15 `af7e689` feat: add pooling-resistant view degradations (R12)
- 09-15 `b2eb9b7` feat: add late teacher sharpening and an entropy-target controller (R11)
- 09-15 `c27cf44` fix: gate the collapse guard and recalibrate the R11/R12 matrices from measurement
- 09-15 `c5bf8db` refactor: consolidate the sharpening and view experiments under R13
- 09-15 `cfbcd95` feat: add opt-in training acceleration switches
- 09-15 `d0b4d59` feat: measure pooled view hardness without training (R12-B0)
- 09-15 `d4b41f4` feat: add the R11 and R12 experiment matrices
- 09-16 `0efe50d` docs: track CLAUDE.md and METHOD.md and fold agent memory into CLAUDE.md for the server move
- 09-16 `24732a7` docs: record how results and checkpoints move to the new server
- 09-16 `5100621` feat: add the long-budget retuning base with guard references from its own plateau
- 09-16 `574b12b` fix: load embedding statistics onto CPU so training runs without a GPU
- 09-16 `797bf1b` feat: add epoch-order data traversal and a 7-task STS evaluation script
- 09-16 `8341a25` chore: track analysis reports and Optuna study databases for server migration
- 09-16 `9071976` feat: add R15 token-latent experiment configs and a gated runner
- 09-16 `a0d8ca2` feat: add R14 budget-scaling configs and runner
- 09-16 `b1adbe7` feat: add R14 analysis overlaying budget-scaling curves on the SimCSE reproduction
- 09-16 `e858865` feat: add token-level masked latent prediction (R15)
- 09-16 `eccd552` feat: add a long-budget retuning space and make the study runner fit 7700-step trials
- 09-17 `3cb66b6` test: cover iBOT token CE heads, token center, and gradient-ratio lambda control
- 09-17 `72f06fe` feat: add iBOT-style token-level prototype CE (R18)
- 09-17 `faeca6b` refactor: read cache, venv, and repository paths from the environment
- 09-18 `3b44aad` feat: set R18 collapse guard from the control plateau and add analysis scripts
- 09-18 `64772bd` feat: add R18 matrix configs and a single-GPU runner
- 09-18 `9ba6d26` docs: record R18 results, verdicts, and the new-server baselines
- 09-18 `aee7940` docs: pre-register R18 predictions, gate, and failure branches
- 09-19 `13ad393` feat: add the wide R18 search space and its tuning base
- 09-19 `6b8487a` feat: add the R18 iBOT search space
- 09-19 `b64e9c0` feat: keep trial checkpoints so tuned runs can be scored on 7 tasks
- 09-19 `d40441b` fix: launch TensorBoard from the configured venv
- 09-19 `e3652ae` feat: prune trial checkpoints that are neither strong nor near the top

### 9/23 (2개)

- 09-20 `b4d0386` docs: record the wide tuning study and what the new-server cycle established
- 09-20 `eed56a1` feat: extend pruning to TensorBoard runs and complete the matrix 7-task record

### 9/30 (3개)

- 09-27 `0ef8f47` docs: add the R19 SimCSE gram-transform report and 7-task results
- 09-27 `1d177db` feat: add gram-transformed InfoNCE to the SimCSE baseline and match the original training setup
- 09-27 `211ea78` docs: record R19 results and reject the gram-transform hypothesis

### 10/28 (5개)

- 10-28 `504a489` chore: keep personal reference reports local
- 10-28 `536eea1` feat: retain reproducible research tools and archive one-off workflows
- 10-28 `e1d2ea3` feat: add bounded joint Optuna optimization and seed confirmation
- 10-28 `e7ee9d0` feat: add controlled covariance component relaxation experiment
- 10-28 `f1192db` refactor: focus the branch on joint covariance optimization

### 11/4 (10개)

- 11-04 `9cdc2df` docs: record bottleneck calibration and GPU smoke evidence
- 11-04 `c11fe95` feat: add paired bottleneck cosine distillation experiment
- 11-04 `d590993` test: keep bottleneck diagnostics separate from primary STS
- 11-04 `ee13213` feat: add independent bottleneck isotropy experiment
- 11-04 `ee1e015` docs: record bottleneck isotropy calibration and smoke evidence
- 11-05 `2965dd3` docs: record fixed baseline verification and direct DINO launch
- 11-05 `60f21c6` docs: report tuned direct bottleneck DINO results
- 11-05 `819e673` docs: analyze loss gradients and training dynamics
- 11-05 `8471057` feat: tune direct bottleneck DINO against fixed FlowDINO baseline
- 11-05 `fffb47b` docs: report completed bottleneck isotropy experiment

### 11/11 (29개)

- 11-10 `06f465d` feat: test a weak student view with tuned mean and covariance penalties
- 11-10 `1b9583e` docs: record weak view validation and GPU admission queue
- 11-10 `207dee6` feat: tune split FlowDINO regularization with fully clean EMA teacher
- 11-10 `38f72fd` fix: inspect untruncated guard commands during controller handoff
- 11-10 `52a2e88` docs: summarize FlowDINO research
- 11-10 `6b5cc51` feat: add paired asymmetric context self-distillation experiment
- 11-10 `6c964eb` docs: record clean EMA smoke validation and search launch
- 11-10 `8621cf6` docs: record context GPU smoke and paired comparison launch
- 11-10 `956d657` feat: continue full EMA search with two concurrent GPU trials
- 11-10 `aecb160` docs: verify two GPU trials and preserve handoff evidence
- 11-10 `eca56e7` feat: resume interrupted weak view trials without overwriting artifacts
- 11-15 `14db227` chore: add TensorBoard launcher, filtered mirror, and stale-run archiver
- 11-15 `3fe4fd9` docs: record latest experiment report states
- 11-15 `4d7486b` docs: point project instructions at the tuned context-teacher design
- 11-15 `a9467b3` chore: track selected joint coviso_relax config
- 11-15 `d7ddf02` feat: tune every context-teacher arm with an equal independent Optuna budget
- 11-15 `ecacdd0` feat: add context-reading teacher experiment with 5-7 sentence windows
- 11-15 `f99a8bd` refactor: remove docstrings from flow-noise augmentation
- 11-16 `35d74f3` feat: pre-register word-prototype DINO heads with independent Optuna studies
- 11-16 `5418cf0` docs: record completed three-axis context-teacher comparison
- 11-16 `56d27c3` feat: tune B and C context teachers over the full joint space
- 11-16 `be730f7` docs: record stopped full context-teacher search and its findings
- 11-16 `f34faca` fix: compare context-teacher student noise only under equal noise settings
- 11-17 `2cd2d67` docs: record word-prototype DINO campaign results and verdicts
- 11-17 `3992273` feat: run context word v2 rounds in batches with a configurable account GPU cap
- 11-17 `632200c` feat: pre-register single-factor interventions for the late dev drop
- 11-17 `6b114e9` feat: pre-register context word targets v2 with late-dev selection
- 11-17 `6be83fc` docs: disclose pre-freeze STS7 of the best Phase B search runs
- 11-17 `e0abf49` feat: tune sharpening and teacher-freeze schedules after the causal interventions

### 11/25 (22개)

- 11-18 `a01f1c4` docs: record late-drop causes and scheduled word-head results
- 11-18 `bf13ddc` docs: add per-space STS7 and geometry of the final Phase B runs
- 11-26 `8fea7a0` feat: evaluate FlowDINO and SimCSE on SentEval and MTEB
- 11-26 `aed6cd5` docs: record complete MTEB results for FlowDINO and SimCSE
- 11-26 `b2277ce` feat: diagnose STS errors of FlowDINO C2 against SimCSE
- 11-26 `e8ac88f` feat: admit GPU jobs beyond two while four or more GPUs stay idle
- 11-27 `4b48a96` docs: add FlowDINO C1 SentEval and MTEB results
- 12-01 `1c2d0a1` fix: draw SRA D2 and example sentences from a fixed corpus sample
- 12-01 `2ad038c` feat: add self-recoverable augmentation for the word-prototype student
- 12-01 `39c0c19` docs: record interim self-recoverable augmentation results
- 12-01 `7483d42` docs: record teacher target shaping results
- 12-01 `827d213` docs: record final self-recoverable augmentation results
- 12-01 `9956692` feat: add a subword-only prototype mask ablation runner
- 12-01 `9a60f39` feat: add teacher target shaping for the word-prototype head
- 12-01 `9fabfdf` docs: record Sinkhorn prior campaign results
- 12-01 `a5a05a2` docs: record subword-mask and entropy-words results
- 12-01 `cd94c21` feat: admit GPU jobs beyond the account limit while four GPUs stay idle
- 12-01 `d018aab` feat: solve the teacher temperature for a target number of effective words
- 12-01 `e2f5904` feat: add a column prior and hub diagnostics to Sinkhorn targets
- 12-01 `e456005` docs: pre-register the self-recoverable augmentation study
- 12-01 `f2b13ab` docs: add SentEval and MTEB results of the prototype-mask variants
- 12-02 `96c0271` docs: add interim SentEval and MTEB results of the SRA arms

합계 167개.

