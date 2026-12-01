# SRA 관련 연구

조사: 2026-12-02. 각 갈래의 대표 연구를 확인한 수준이며, 2024–2026년 연구는 충분히 보지 못했다.
이번 조사에서는 SRA와 같은 조합(EMA teacher의 MLM으로 복원 가능한 위치를 골라 채운 문장을 자기증류의 student 뷰로 쓰는 방식)을 찾지 못했다.

## 1. MLM 치환을 텍스트 증강으로

- **SimCSE** (Gao et al., 2021): MLM으로 15%를 바꾼 문장을 양성 쌍으로 쓰면 STS-B가 크게 떨어진다(DiffCSE 논문의 재인용). [arXiv 2104.08821](https://arxiv.org/pdf/2104.08821)
- **Contextual augmentation** (Kobayashi, NAACL 2018) / **Conditional BERT** (Wu et al., ICCS 2019): 언어모델이 제안한 단어로 치환, 레이블 조건부 LM. 분류 과제 개선.
  [arXiv 1805.06201](https://www.arxiv.org/abs/1805.06201), [arXiv 1812.06705](https://arxiv.org/pdf/1812.06705)
- **SSMBA** (Ng et al., EMNLP 2020): MLM으로 가린 뒤 사전학습 BERT로 복원해 예시를 생성. OOD 강건성 개선. 메커니즘이 가장 가깝지만 외부 고정 BERT, 학습 전 정적 생성, 무작위 위치다.
  [arXiv 2009.10195](https://arxiv.org/abs/2009.10195)
- **DiffCSE** (Chuang et al., NAACL 2022): 고정 MLM 생성기로 치환하고, 바뀐 토큰을 맞히는 차이 기반 보조 손실에 사용. SimCSE 대비 STS +2.3. [ACL](https://aclanthology.org/2022.naacl-main.311)
- **COCO-LM** (Meng et al., NeurIPS 2021): 보조 생성기의 MLM 치환·자르기로 문장 대조 학습. 보조 모델이 본 모델 피드백을 받지 않는 점을 한계로 적었다.
  [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/c2c2a04512b35d13102459f8784f1a2d-Abstract.html)
- **SDA** (LREC-COLING 2024): 의미 일관성과 표현 다양성의 균형. 규칙 기반 이산 증강(구두점, 조동사, 이중 부정)이 무작위 이산 증강보다 낫다.
  [arXiv 2210.03963](https://arxiv.org/abs/2210.03963v3)
- **ESimCSE** (COLING 2022): 의미를 유지하는 단어 반복 + momentum contrast, SimCSE 대비 +2.02. [ACL](https://aclanthology.org/2022.coling-1.342)
- **ConSERT** (2021): token shuffle·cutoff·adversarial·dropout 뷰. [arXiv 2105.11741](https://arxiv.org/pdf/2105.11741)
- **AugCSE** (AACL 2022): 다양한 증강 + 증강 종류 판별기(역전파 반전). [ACL](https://aclanthology.org/2022.aacl-main.30)

SRA와의 관계: recoverable 규칙은 문맥이 강하게 예측하는(정보가 적은) 위치만 바꾸므로, SDA·ESimCSE가 말하는 의미 일관성을 모델이 스스로 맞추는 장치로 볼 수 있다.
단, 부정어 치환("not" → "italics")처럼 복원 가능성이 의미 보존을 보장하지는 않는다.

## 2. 가릴 위치 선택 (대부분 어려운 곳이 유리)

- **PMI-Masking** (ICLR 2021): 무작위 마스킹은 얕은 국소 단서로 풀리므로 비효율적이다. 공기 n-gram을 함께 가린다. [arXiv 2010.01825](https://arxiv.org/pdf/2010.01825)
- **Neural Mask Generator** (EMNLP 2020): 강화학습 마스킹 정책. 최적 규칙은 모델·도메인에 따라 다르다. [ACL](https://aclanthology.org/2020.emnlp-main.493)
- **AttMask** (ECCV 2022): iBOT에서 EMA teacher attention이 높은 패치를 가린다. 무작위보다 빠르고 좋다. [arXiv 2203.12719](https://arxiv.org/abs/2203.12719)
- **Hard Patches Mining** (CVPR 2023): 모델이 패치별 복원 손실을 예측해 어려운 곳을 가린다. 쉬움→어려움 커리큘럼.
  [CVF](https://openaccess.thecvf.com/content/CVPR2023/html/Wang_Hard_Patches_Mining_for_Masked_Image_Modeling_CVPR_2023_paper.html)
- **ADIOS** (ICML 2022): 표현 거리를 최대화하는 적대적 마스크. [PMLR](https://proceedings.mlr.press/v162/shi22d.html)

SRA와의 관계: 이 연구들은 가린 부분을 복원하는 목적에서 어려운 곳이 유리하다고 본다. SRA는 바뀐 문장이 원문과 같은 표현을 내도록 하는 불변성 목적이라,
정보가 많은 단어를 바꾸면 정답 자체가 틀려진다. 중간 결과의 recoverable > random > surprising은 이 차이와 맞는다(검증하지 않은 해석).
HPM의 쉬움→어려움 커리큘럼은 Phase 3(KL 목표 ρ 제어기)와 같은 발상이다.

## 3. 학습되거나 선택되는 뷰

- **InfoMin** (Tian et al., NeurIPS 2020): 좋은 뷰는 과제에 필요한 정보만 공유한다. 너무 많이·너무 적게 공유하면 나쁘고 최적점이 있다.
  [NeurIPS](https://papers.nips.cc/paper/2020/hash/4c2e5eaae9152079b9e95845750bb9ab-Abstract.html)
- **Viewmaker** (Tamkin et al., ICLR 2021): 크기 제한 섭동 생성기를 인코더와 적대적으로 학습. 학습된 뷰 + 수작업 뷰가 강건성을 높인다.
  [arXiv 2010.07432](https://arxiv.org/abs/2010.07432v1)
- **SelfAugment** (Reed et al., CVPR 2021): 레이블 없이 자기지도 지표로 증강 정책 선택.
  [CVF](https://openaccess.thecvf.com/content/CVPR2021/html/Reed_SelfAugment_Automatic_Augmentation_Policies_for_Self-Supervised_Learning_CVPR_2021_paper.html)

SRA와의 관계: ρ 0.25의 붕괴, surprising의 하락은 InfoMin의 "공유 정보가 너무 적은" 쪽과 맞는다. S5(자기 생성 + flow noise)의 우위는 Viewmaker의 결합 결과와 같은 방향이다.

## 4. 생성기와 본 모델의 공동 진화

- **ELECTRA** (Clark et al., ICLR 2020): 작은 생성기(판별기의 1/4–1/2)를 함께 학습하는 것이 2단계(생성기 고정)보다 좋았다. [arXiv 2003.10555](https://arxiv.org/pdf/2003.10555)
- **SimLM** (2022): 고정 생성기와 공동 학습 생성기에 유의한 차이 없음. [arXiv 2207.02578](https://arxiv.org/pdf/2207.02578)
- **Fast-ELECTRA**: 공동 학습 생성기 대신 기존 언어모델 사용. [ICLR 2024 slides](https://www.iclr.cc/media/iclr-2024/Slides/19329.pdf)

SRA와의 관계: ELECTRA의 생성기는 공동 진화하는 동안에도 MLM 손실로 학습된다. SRA의 self 증강자는 DINO 목적의 vocab head를 쓰므로 MLM 능력을 잃는다(D1 57% → 25%).
고정 외부 증강자(S3)가 self(S1)보다 나은 중간 결과는 선행 연구와 모순되지 않으며, 공진화가 이득이 되려면 증강자가 MLM을 계속 학습해야 한다는 조건을 시사한다
(후보: teacher vocab head의 MLM 보조 손실, MLM으로 따로 학습되는 증강자 사본).

## 이번 연구가 주장할 수 있는 새로운 점 (중간 결과 기준)

1. 불변성 학습에서는 복원 가능성(마스킹 surprisal)으로 고른 쉬운 위치가 좋은 뷰를 만든다. 가릴 위치 선택 연구의 주류와 반대 방향이다.
2. 자기 생성 증강과 연속 노이즈(flow noise)는 보완적일 수 있다.
3. 목적이 다른 학습(DINO)을 따라가는 자기 증강자는 증강 능력이 퇴화한다.
