"""외부 CSV 또는 제공받은 CSV를 해시 확인 후 data/raw에 배치합니다."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--file", type=Path, help="제공받은 원본 CSV")
    source.add_argument("--url", help="공개 CSV 직접 다운로드 URL")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data/source.json").read_text(encoding="utf-8"))
    if args.file:
        payload = args.file.read_bytes()
    else:
        url = args.url or manifest.get("public_download_url")
        if not url:
            parser.error(
                "공개 데이터 URL이 아직 등록되지 않았습니다. --file로 제공받은 CSV를 지정하거나 --url을 입력하세요."
            )
        if not url.startswith("https://"):
            parser.error("HTTPS 다운로드 URL을 입력하세요.")
        with urlopen(url, timeout=120) as response:
            payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != manifest["sha256"]:
        raise ValueError(
            "원본 CSV의 SHA-256이 일치하지 않습니다. HTML 페이지나 다른 버전의 파일인지 확인하세요."
        )
    destination = ROOT / "data/raw" / manifest["name"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    print(f"데이터 준비 완료: {destination.name} / SHA-256 일치")


if __name__ == "__main__":
    main()
