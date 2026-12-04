# 웹소설 리뷰의 가치 요소 분류

[GitHub 저장소](https://github.com/redpain-spec/webnovel-review-classification) · [제출 보고서 PDF](reports/webnovel_report.pdf) · [실험 노트북](notebooks/webnovel_experiment.ipynb)

웹소설 리뷰가 **서사·전개, 캐릭터, 세계관·설정, 문체·표현, 감정·여운** 중 어떤 요소를 언급하는지 분류합니다. 한 리뷰에 여러 라벨을 부여하며, 다섯 요소가 모두 없으면 `구체적 요소 없음`으로 표시합니다. 작품의 객관적 가치를 점수화하는 모델은 아닙니다.

ChatGPT로 생성한 한국어 합성 리뷰 5,000행을 사용했습니다. 저장된 완료 실험에서 선택한 모델은 **동결 KoSRoBERTa 임베딩 + Logistic Regression**이며, 테스트 정확도는 **0.8200**, Macro-F1은 **0.9497**입니다. 실제 독자 리뷰에 대한 일반화 성능은 확인하지 않았습니다.

## 데이터 출처와 준비

- 출처: 개인 과제의 요청에 따라 ChatGPT가 생성한 합성 리뷰입니다. 수집·크롤링한 공개 코퍼스가 아닙니다.
- 구성: 기본 사례 변형 500행 + 분할별 문구 조합 2,000행 + 학습 전용 신규 문구 조합 2,500행입니다.
- 제공 파일명: `webnovel_reviews_5000.csv`. 원본 전체와 분할 CSV는 저장소에 포함하지 않습니다.
- **공개 다운로드 링크는 아직 등록되지 않았습니다.** 처음 방문한 사람의 완전한 재현을 위해 저장소 소유자가 별도 데이터 배포처의 직접 다운로드 URL을 `data/source.json`에 등록해야 합니다. 이 단계는 제출 전 남아 있습니다.

원본을 별도로 제공받았다면 저장소 루트에서 실행합니다.

```bash
python scripts/fetch_data.py --file "/path/to/webnovel_reviews_5000.csv"
```

공개 링크를 등록한 후에는 다음 명령으로 받을 수 있습니다.

```bash
python scripts/fetch_data.py
```

도구는 SHA-256을 확인한 뒤 `data/raw/`에 저장합니다. ZIP으로 묶은 다운로드 링크나 HTML 공유 화면이 아니라 **CSV 원본 바이트를 반환하는 URL**이 필요합니다. 자세한 조건은 [데이터 안내](data/README.md)에 있습니다.

## 설치

검증 환경은 Windows, Python 3.9.25입니다. 실제 환경의 주요 패키지 버전을 `requirements.txt`와 `configs/environment.json`에 기록했습니다. 새 환경에서는 설치 가능 여부와 장치별 PyTorch 구성을 확인해야 합니다.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 실행

저장소 루트에서 실행합니다. 학습 전에 위 데이터 준비를 완료해야 합니다.

```bash
# 짧은 기능 확인: 5단계 × 5모델 × 2회 = 50회, 인코더 생략
python -m src.train --config configs/smoke.json --output runs/smoke

# 전체 실험: A–D 각 200회, E 1,000회, F 40회 = 1,840회
python -m src.train --config configs/full.json --output runs/full

# 사전학습 인코더를 제외한 1,800회 실험
python -m src.train --config configs/full.json --output runs/tfidf --skip-encoder
```

`configs/full.json`의 seed는 **42**입니다. 각 모델의 Optuna TPE seed는 `42 + 모델 순서`이며, 단계마다 초기화합니다. 10회마다 누적 최고 검증 기록이 `experiments.csv`, `checkpoints.csv`에 저장됩니다. 최신 정리본에 맞춰 화면 출력은 100회마다, 그리고 단계 종료 시 표시합니다. 미수렴 시도는 실패로 기록하고 선택에서 제외합니다. 횟수는 epoch 수가 아니라 후보 설정의 학습·검증 횟수입니다.

전체 학습 시간은 CPU/GPU와 캐시에 따라 달라집니다. 인코더는 첫 실행에 모델 다운로드가 필요하며, `jhgan/ko-sroberta-multitask`의 revision `8fca7c9c98c26599be0e14b9916b11a756a26f19`를 사용합니다. 인코더의 원래 tokenizer와 ID를 사용하며 가중치를 미세조정하지 않습니다.

Jupyter에서는 설치된 환경의 커널을 선택하고 `notebooks/webnovel_experiment.ipynb`를 위에서부터 실행합니다. 공개 노트북의 출력은 비웠으며, 기존 완료 결과는 `results/recorded/`에 보존했습니다. 새 실행은 `runs/`에 저장되므로 기존 보고 결과를 덮어쓰지 않습니다.

학습·평가 코드는 **8.1 새 리뷰 입력**에서 끝납니다. 9번 자동 리포트 작성 코드는 삭제했습니다. 새 실행에서는 평가 CSV·summary.json·그래프·모델을 저장하며 보고서 PDF와 report.md는 자동 생성하지 않습니다. 평가 요약 JSON 저장은 최신 코드처럼 8번에 유지했습니다. `reports/webnovel_report.pdf`는 별도로 작성한 최신 6쪽 제출 문서이며, `results/recorded/summary.json`은 완료 실행의 보존 기록입니다.

보고서는 제출자가 지정한 `웹소설_리뷰_분류_보고서_제출본(1).pdf`의 내용을 그대로 사용하고 저장소에서는 `reports/webnovel_report.pdf`로 제공합니다.

### 저장 모델로 새 리뷰 예측

```bash
python -m src.predict --model runs/full/best_model.joblib --text "마법의 제한이 일관되고 문장도 간결했습니다."
```

예상 출력 형식은 `{"review": "...", "prediction": ["세계관·설정", "문체·표현"]}`입니다. 모델 파일은 배포하지 않으며 위 전체 학습 명령으로 재생성합니다. 짧은 확인 실험의 모델은 `runs/smoke/best_model.joblib`에 저장됩니다.

## 데이터 분할과 어휘

CSV의 기존 `split`을 유지합니다. 제공 데이터에 있는 분할이며 공인 벤치마크의 공식 분할은 아닙니다. 같은 `family_id`의 변형은 한 분할에만 배치합니다. 동일 문장과 그룹이 학습·보정·검증·테스트를 가로지르지 않는지 검사합니다.

| 용도 | 행 수 | family 수 |
|---|---:|---:|
| 기본 fit | 1,200 | 240 |
| 확대 fit: 기본 fit + 신규 학습 데이터 | 3,700 | 1,490 |
| 임계값 보정 | 300 | 60 |
| validation | 500 | 100 |
| test | 500 | 100 |

기본 fit은 확대 fit의 부분집합입니다. 확대 fit 3,700 + 보정 300 + validation 500 + test 500 = 5,000행입니다. 빈 문장과 완전 중복은 각각 0건이었습니다.

기본 어휘는 NFKC 정규화, 소문자화, `[가-힣A-Za-z0-9]+` 토큰화 후 **기본 fit에서만** 최소 빈도 2로 구축했습니다. `<UNK>` ID는 0이며, 포함 어휘 수는 **852개**입니다. validation의 미등록 토큰은 **4,439 / 8,005 = 55.45%**입니다. `vocab.json`은 이 기준선용 어휘입니다. 선택 모델의 인코더 토큰 사전과는 별개입니다.

단어·형태소 TF-IDF의 어휘와 IDF는 해당 단계의 fit에서만 학습합니다. 미등록 단어는 `UNK_TOKEN`으로 치환하며, 이 토큰이 fit에서 등장하지 않았다면 TF-IDF에서는 무시됩니다. 토큰·ID 예시 3개는 `results/recorded/token_examples.json`에 있습니다.

## 평가 기준

모델 선택 점수는 `(정확도 + Macro-F1 + Micro-F1 + 리뷰별 F1) / 4`입니다. 정확도는 해당 리뷰의 **전체 라벨 집합**이 일치한 비율입니다. 관련 F1 지표가 중복되므로 이 평균을 보편적 종합 점수로 해석하지 않습니다. Precision, Recall, Hamming loss, Jaccard와 클래스별 혼동행렬 수치도 저장합니다. 리뷰 단위 분류이므로 span 지표는 사용하지 않습니다.

fit으로 학습하고, 학습 내부에서 분리한 calibration 300행으로 임계값을 보정하고, validation으로 설정과 최종 모델을 선택합니다. test 결과로 재선정하지 않습니다. 다만 이 test는 이전 실험과 축소 실행에서도 사용한 분할이므로 새 외부 블라인드 테스트는 아닙니다.

## 주요 결과

### 과제의 A·B·C: 한 요인 비교

동일한 기본 fit 1,200행, validation 500행, test 500행을 사용한 보완 실험입니다. A는 최빈 라벨 집합, B는 MultinomialNB의 unigram, C는 B에 bigram만 추가합니다. B·C 모두 alpha=1, 최소 빈도=2, L2 정규화, IDF 사용으로 고정했습니다. 이 비교를 통해 최종 모델을 다시 선택하지 않았습니다.

| 모델 | test Accuracy | test Macro-F1 | test 선택 지표 평균 |
|---|---:|---:|---:|
| A: 최빈 라벨 집합 | 0.1000 | 0.0303 | 0.0760 |
| B: NB unigram | 0.3820 | 0.6221 | 0.5762 |
| C: NB unigram + bigram | 0.3480 | 0.4611 | 0.4452 |

bigram 추가로 Macro-F1이 0.1611 낮아졌습니다. 적은 기본 fit과 높은 미등록어 비율에서 인접 단어 특징이 더 희소해졌을 가능성이 있으나, 이 원인을 별도 실험으로 확정하지는 않았습니다.

### Optuna 확장 실험

아래 A–E는 위 과제의 A·B·C와 별개인 **탐색 단계 이름**입니다. 각 단계의 첫 200회에서 얻은 검증 최고값을 비교합니다. 단계마다 최적 설정도 달라질 수 있으므로 단일 요인의 순수 효과로 주장하지 않습니다.

| 단계 | 변경 내용 | 검증 평균 |
|---|---|---:|
| A_baseline | 기본 fit + 단어 특징 | 0.5974 |
| B_threshold | 임계값 보정 추가 | 0.6101 |
| C_morph | 형태소 특징 선택 추가 | 0.6860 |
| D_char | 문자 및 결합 특징 선택 추가 | 0.6809 |
| E_augmented | 학습 전용 합성 데이터 추가 | 0.8605 |

E단계를 1,000회까지 탐색한 최고 검증 평균은 **0.8748**입니다. F단계는 별도 예산 40회의 사전학습 인코더 실험이며, 검증 평균 **0.9147**로 최종 선택되었습니다.

| test 평가 대상 | Accuracy | Macro-F1 | Micro-F1 | 리뷰별 F1 | 평균 |
|---|---:|---:|---:|---:|---:|
| A_baseline 단계의 선택 모델 | 0.3040 | 0.6540 | 0.6809 | 0.6768 | 0.5789 |
| 최종 KoSRoBERTa + LR | 0.8200 | 0.9497 | 0.9457 | 0.9462 | 0.9154 |

![Test 성능과 E단계 탐색 횟수별 검증 점수](results/recorded/comparison.png)

두 모델 사이에는 학습 데이터와 특징·모델·보정이 함께 달라집니다. 전체 파이프라인 비교에서 정확도는 **51.6%p**, Macro-F1은 **29.58%p** 높았습니다. 개별 변경의 인과 효과나 실제 서비스 개선량을 뜻하지 않습니다.

## 결과 파일

- `vocab.json`: 기준선의 train 전용 어휘와 ID
- `results/recorded/controlled_abc.csv`: 고정 A·B·C의 validation/test 비교
- `stage_comparison.csv`, `budget_comparison.csv`, `model_scores.csv`: 단계·탐색 예산·모델별 비교
- `experiments.csv`, `checkpoints.csv`: 완료 실험 1,840개와 10회 단위 누적 최고 기록 184개
- `test_metrics.csv`, `class_metrics.csv`: 최종 test 지표와 클래스별 TN/FP/FN/TP
- `error_analysis_10.csv`: 서로 다른 family에서 고른 오답 10개와 가능한 원인
- `new_inputs.csv`: 직접 작성한 새 입력 5개의 예측
- `vocabulary_summary.json`, `token_examples.json`: 미등록어 비율과 토큰 ID 예시
- `provenance.json`, `validation.json`: 결과 출처와 재계산 검증 기록
- `reports/webnovel_report.pdf`: 6쪽 보고서

완료 요약에는 1,840회 시도·성공이 기록되어 있습니다. 재실험이 끝난 뒤 전체 실험 로그 1,840개와 체크포인트 184개를 확보하여 기존 요약·단계별 최고 점수와 일치함을 확인했습니다. 기존 test 예측 500건으로 최종 지표를 재계산해 일치 여부도 확인했습니다.

## 한계와 제출

데이터와 라벨이 합성이고 독립적인 사람의 검수가 없습니다. family 분리로 완전 중복 누출은 차단했으나 문구·표현 양식의 유사성은 남을 수 있습니다. 500개 test 행은 100개 family의 변형이므로 500개의 완전히 독립적인 평가 사례로 볼 수 없습니다. 오답 90건 중에는 라벨 기준이 모호하거나 정답 라벨이 누락되었을 가능성이 있는 문장도 있습니다.

코드·결과·문서에 대한 변경과 AI 사용 범위는 [changes.md](changes.md), 제출 직전 확인은 [docs/SUBMISSION_CHECKLIST.md](docs/SUBMISSION_CHECKLIST.md)를 참조하십시오. **최종 제출물은 GitHub 저장소 URL과 PDF입니다. ZIP은 업로드할 파일을 전달하기 위한 묶음이며 제출물을 대신하지 않습니다.**
