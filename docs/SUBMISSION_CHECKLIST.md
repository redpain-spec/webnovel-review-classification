# 제출 점검

## 5번: GitHub

| 항목 | 파일 및 상태 |
|---|---|
| 전처리·어휘·학습·평가 | `src/train.py`, `notebooks/webnovel_experiment.ipynb` |
| 저장 모델의 새 입력 | `src/predict.py` |
| 환경·설정·seed | `requirements.txt`, `configs/full.json`, seed 42 |
| README 주제·설치·실행·결과 | `README.md` |
| 데이터 출처 | AI 생성 합성 리뷰임을 명시 |
| 데이터 다운로드 | **미완료: 별도 공개 링크 등록 필요**. 제공받은 CSV의 로컬 준비 명령은 구현됨 |
| 어휘·OOV·토큰 ID | `vocab.json`, `results/recorded/vocabulary_summary.json`, `token_examples.json` |
| 비교·평가 | `controlled_abc.csv`, `stage_comparison.csv`, `test_metrics.csv`, `class_metrics.csv` |
| 오류 10개·새 입력 5개 | `error_analysis_10.csv`, `new_inputs.csv` |
| 수정·외부 참고·AI·역할 | `changes.md`, 개인 과제 |
| 원본 전체·모델·환경·캐시 제외 | 공개 대상 검사와 `.gitignore` 적용 |
| 모델 재학습 | README 전체 학습 명령 |

저장소 루트에서 `python scripts/check_release.py`로 파일 구성을 확인할 수 있습니다. `runs/`와 `data/raw/`는 로컬 전용이며 업로드하지 않습니다.

## 6번: 최종 제출

- 보고서: `reports/webnovel_report.pdf`, 6쪽
- 코드의 마지막 단계: 8.1 새 리뷰 입력. 9번 자동 리포트 작성 코드 삭제 완료
- PDF는 별도 작성된 제출 문서이며, 학습 코드가 PDF를 자동 생성한다고 안내하지 않음
- 포함 내용: 문제와 데이터 / 어휘 구축 / 모델과 구현 / 비교 실험 / 오류와 한계
- 최종 제출은 **본인이 생성한 GitHub 저장소 URL + PDF**입니다.
- 제출 저장소: https://github.com/redpain-spec/webnovel-review-classification
- 보고서는 제출자가 지정한 `웹소설_리뷰_분류_보고서_제출본(1).pdf`의 원본 바이트를 그대로 게시합니다.
- ZIP을 제출용 GitHub URL 대신 내지 않습니다.
- 비공개 저장소라면 담당 교수에게 열람 권한을 부여합니다.
- 제공 과제 안내의 기한은 ‘기말고사 주까지’입니다. 정확한 날짜는 수업 공지를 확인해야 합니다.

## 업로드 순서

1. 공개 데이터 링크를 등록하고 새 환경에서 다운로드를 확인합니다.
2. 위 GitHub 저장소에 공개 대상 파일을 게시합니다. 변경할 때에도 원본 데이터·모델·캐시는 제외합니다.
3. GitHub에서 README, 코드, 어휘, 결과표, 보고서를 직접 열어 확인합니다.
4. 저장소 URL과 PDF를 제출합니다.
