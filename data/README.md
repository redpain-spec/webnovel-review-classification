# 데이터 배포 안내

이 프로젝트는 ChatGPT로 생성한 합성 리뷰 5,000행을 사용합니다. 공개 코퍼스에서 내려받은 자료가 아니며, 현재 공개 다운로드 주소가 없습니다.

과제 지침에 따라 원본 전체는 GitHub에서 제외했습니다. 원본과 train/valid/test 분할을 모두 저장소에 넣거나, 원본을 Base64·압축 문자열·템플릿 전체로 바꾸어 코드에 숨겨 넣지 않았습니다.

제출 전 저장소 소유자가 해야 할 작업은 다음과 같습니다.

1. 원본 CSV를 별도 배포처에 올리고 접근 가능한 직접 다운로드 URL을 만듭니다.
2. `data/source.json`의 `public_download_url`에 그 주소를 입력합니다.
3. 새 폴더에서 `python scripts/fetch_data.py`를 실행해 해시 검증과 데이터 준비가 되는지 확인합니다.
4. README의 공개 링크 미등록 상태를 갱신합니다.

공개 배포가 불가능한 경우에는 교수에게 원본을 별도로 제공하고, README에 제한된 접근 방법을 명시해야 합니다. 이 경우 공개 방문자 전체가 문서만으로 재현할 수 있는 조건은 충족하지 못합니다.

필수 열은 `review_id`, `family_id`, `review_text`, `split`, `is_synthetic`, `generation_method`와 여섯 이진 라벨입니다. `split`은 train 4,000행, valid 500행, test 500행이어야 합니다. 상세 해시와 파일명은 `source.json`을 사용합니다.
