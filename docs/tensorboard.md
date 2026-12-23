# TensorBoard 로그 관리

## 실행과 파일 역할

프로젝트 루트에서 실행한다. 기본 주소는 `http://127.0.0.1:6011`이다.

```bash
bash scripts/tensorboard.sh
```

- `scripts/tensorboard.sh`: 최근 3일 안에 이벤트가 갱신된 campaign을 10초마다
  검색하여 `results/tensorboard/`에 연결하고, 필터와 TensorBoard를 실행한다.
- `scripts/tensorboard_filtered.py`: 연결된 원본에서 아래 7개 scalar만 복사한다.
  화면에서 사용하는 경로는 `results/tensorboard_filtered/`다.
- `scripts/archive_old_runs.sh`: 기본 3일 동안 이벤트 갱신이 없는 항목을
  `results/tensorboard/`에서 보관함으로 이동한다. **필터 사본은 이동하지 않는다.**
  방금 완료된 실험도 시간 기준으로는 보관 대상이 아니므로, 완료 실험 목록 정리와는 다르다.

| 화면에 표시하는 지표 | 의미 |
| --- | --- |
| `eval/sts_b_dev_spearman` | STS-B dev 성능 |
| `eval/alignment` | alignment |
| `eval/uniformity` | uniformity |
| `eval/effective_rank` | effective rank |
| `train/KL_pt_ps` | teacher/student KL |
| `train/weighted_mean` | 가중 mean 손실 |
| `train/weighted_cov` | 가중 covariance 손실 |

원본 전체 지표는 `results/experiments/<campaign>/results/tensorboard/`에 있다.
학습 로그와 checkpoint는 별도로 보존한다.

## 2026-11-17 정리

사용자 요청: 완료된 실행 중 중요한 3~4개를 제외하고 아카이브한다.
`state.json`의 `stage: complete`와 보고서를 확인한 뒤, 현재 표시 중이던 완료 실행
156개에서 다음 4개를 남겼다. 진행 중인 `context_word_20261117`은 유지했다.

| 남긴 실행 (모두 seed 42) | 목적 | 마지막 dev ×100 |
| --- | --- | --- |
| `vproto_vocab_proto_20261116_search_C1_t16_s42` | 학습하는 어휘 head의 후반 하락 대조군 | 74.33 |
| `vproto_vocab_proto_20261116_search_C2_t9_s42` | 동결 어휘 head의 후반 하락 대조군 | 74.78 |
| `vproto_late_drop_20261117_iv_C1_t16_sharpen_off_s42` | C1에서 step 1000부터 sharpening 해제 | 77.11 |
| `vproto_late_drop_20261117_iv_C2_t9_sharpen_off_s42` | C2에서 step 1000부터 sharpening 해제 | 78.28 |

이는 후반 하락과 개입 효과를 짝지어 비교하기 위한 표시 선택이다.
최종 모델 선택은 기존 3시드 dev 기준을 그대로 따른다(C1 trial 29, C2 trial 9,
C3 trial 11). 위 C1 trial 16을 최종 선택 모델로 해석하지 않는다.

나머지 표시 실행 **152개**(vocab_proto 136개, late_drop 16개)의 필터 사본을
다음 위치로 옮겼다. 이벤트 파일은 삭제하거나 다시 쓰지 않았다.

```text
results/tensorboard_archive/2026-11-17_finished/
├── manifest.json             # 남긴 실행, 이동 전후 경로, 이벤트 SHA-256
├── filtered/
│   ├── vocab_proto_20261116/  # 136개
│   └── late_drop_20261117/    # 16개
└── links/                    # campaign 원본 전체 지표로 연결
```

완료 campaign 두 개의 `results/tensorboard/<campaign>` 연결은 기존 11월 16일
정리 방식에 맞춰 안내문인 일반 파일로 교체했다. 자동 검색은 이 파일이 있으면
다시 연결하지 않는다. 남긴 4개의 필터 사본은 원래 화면 경로에 있다.

원본 이벤트 159개와 이동한 필터 이벤트 152개의 SHA-256을 이동 전후 비교했다.
원본 수가 표시 실행 수보다 많은 것은 7개 선택 지표가 없는 실행도 포함하기 때문이다.
이미 보관된 이전 실험과 별도 포트 6007의 TensorBoard는 변경하지 않았다.

## 보관한 로그 다시 보기

보관한 152개 실행의 선택 지표를 별도 포트에서 연다.

```bash
source scripts/env.sh
uv run --no-sync python -m tensorboard.main \
  --logdir results/tensorboard_archive/2026-11-17_finished/filtered \
  --host 127.0.0.1 --port 6012 --reload_interval 10 --load_fast=false
```

완료 campaign의 **전체 실행·전체 지표**를 보려면 위 `--logdir`를
`results/tensorboard_archive/2026-11-17_finished/links`로 바꾼다.

개별 실행을 기본 화면에 복구할 때는 `manifest.json`에서 해당 항목의
`to` 경로를 `from` 경로로 이동한다. 경로는 프로젝트 루트를 기준으로 한다.
campaign 안내문을 지우면 자동 검색이 전체 campaign을 다시 연결할 수 있으므로,
선별한 실행만 복구할 때는 안내문을 유지한다.

현재 필터는 프로세스 재시작마다 PID 하위 경로를 새로 생성하므로 같은 실행이
중복 표시될 수 있다. 이번 작업에서는 서비스를 재시작하지 않고, 10초 주기의
TensorBoard 갱신으로 제거된 경로가 목록에서 빠지는지 확인한다.
