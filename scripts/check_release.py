"""공개할 파일만 검사합니다. ignored 경로는 업로드 대상이 아닙니다."""

from pathlib import Path
import ast
import json

ROOT = Path(__file__).resolve().parents[1]
IGNORED = {"runs", "__pycache__", ".ipynb_checkpoints", ".venv", "venv", ".git"}
FORBIDDEN = {".joblib", ".pkl", ".pickle", ".pt", ".pth", ".safetensors", ".onnx", ".bin", ".pyc"}


def public_files():
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if not path.is_file() or any(part in IGNORED for part in relative.parts):
            continue
        if relative.parts[:2] == ("data", "raw"):
            continue
        yield path


def main():
    files = list(public_files())
    for path in files:
        assert path.suffix not in FORBIDDEN, path
        assert path.stat().st_size < 10_000_000, path
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8"))
    for name in [
        "README.md",
        "changes.md",
        "requirements.txt",
        "vocab.json",
        "configs/full.json",
        "results/recorded/controlled_abc.csv",
        "results/recorded/error_analysis_10.csv",
        "results/recorded/new_inputs.csv",
    ]:
        assert (ROOT / name).is_file(), name
    notebook = json.loads(
        (ROOT / "notebooks/webnovel_experiment.ipynb").read_text(encoding="utf-8")
    )
    assert all(not c.get("outputs") for c in notebook["cells"])
    print(f"공개 대상 {len(files)}개: 원본 데이터·모델·캐시 없음, Python 문법 확인 완료")
    manifest = json.loads((ROOT / "data/source.json").read_text(encoding="utf-8"))
    if not manifest.get("public_download_url"):
        print("제출 전 필요: data/source.json에 공개 다운로드 URL 등록")


if __name__ == "__main__":
    main()
