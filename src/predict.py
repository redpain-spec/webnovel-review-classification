"""학습 후 저장한 모델로 새 리뷰를 분류합니다."""

import argparse
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["서사·전개", "캐릭터", "세계관·설정", "문체·표현", "감정·여운", "구체적 요소 없음"]


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip()


@lru_cache(maxsize=1)
def get_kiwi():
    from kiwipiepy import Kiwi

    return Kiwi()


def tokenize(text, mode):
    if mode == "morph":
        return [
            t.form.lower()
            for t in get_kiwi().tokenize(normalize(text))
            if not t.tag.startswith("S")
        ]
    return re.findall(r"[가-힣A-Za-z0-9]+", normalize(text).lower())


def transform(texts, bundle):
    if bundle["kind"] == "encoder":
        from sentence_transformers import SentenceTransformer

        config = json.loads((ROOT / "configs/full.json").read_text(encoding="utf-8"))
        encoder = SentenceTransformer(bundle["encoder_name"], revision=config["encoder_revision"])
        return encoder.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            batch_size=config["encoder_batch_size"],
            show_progress_bar=False,
        )
    features = bundle["features"]
    matrices = []
    if features.get("word_vectorizer") is not None:
        vocabulary = features["vocab"]
        encoded = [
            " ".join(
                t if t in vocabulary else "UNK_TOKEN" for t in tokenize(text, features["word_mode"])
            )
            or "UNK_TOKEN"
            for text in texts
        ]
        matrices.append(features["word_vectorizer"].transform(encoded))
    if features.get("char_vectorizer") is not None:
        matrices.append(
            features["char_vectorizer"].transform([normalize(t) for t in texts])
            * features["char_weight"]
        )
    return matrices[0] if len(matrices) == 1 else hstack(matrices, format="csr")


def predict(texts, model_path):
    if not texts or any(not normalize(text) for text in texts):
        raise ValueError("내용이 있는 리뷰를 입력하세요.")
    bundle = joblib.load(model_path)
    matrix = transform(texts, bundle)
    model = bundle["model"]
    thresholds = bundle["thresholds"]
    if thresholds is None:
        prediction = model.predict(matrix)
    else:
        scores = (
            model.predict_proba(matrix)
            if hasattr(model, "predict_proba")
            else model.decision_function(matrix)
        )
        prediction = np.asarray(scores) > np.asarray(thresholds)
    prediction = np.asarray(prediction, dtype=int)
    prediction = np.column_stack([prediction, (prediction.sum(axis=1) == 0).astype(int)])
    return [
        {"review": text, "prediction": [name for name, value in zip(LABELS, row) if value]}
        for text, row in zip(texts, prediction)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=ROOT / "runs/full/best_model.joblib")
    parser.add_argument("--text", action="append", required=True)
    args = parser.parse_args()
    print(json.dumps(predict(args.text, args.model), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
