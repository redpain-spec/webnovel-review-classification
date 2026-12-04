import argparse
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="웹소설 리뷰 Optuna 학습 및 평가")
parser.add_argument("--data", type=Path, default=PROJECT / "data/raw/webnovel_reviews_5000.csv")
parser.add_argument("--config", type=Path, default=PROJECT / "configs/full.json")
parser.add_argument("--output", type=Path, default=PROJECT / "runs/full")
parser.add_argument("--skip-encoder", action="store_true")
RUN_OPTIONS = parser.parse_args()
import matplotlib

matplotlib.use("Agg")


# %% 5
from pathlib import Path
from collections import Counter, OrderedDict
from functools import lru_cache
import json, re, unicodedata, warnings, hashlib
import joblib
import numpy as np
import pandas as pd
import optuna
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import multilabel_confusion_matrix
from IPython.display import display

optuna.logging.set_verbosity(optuna.logging.WARNING)

# %% 7
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
DATA = ROOT / "data/raw/webnovel_reviews_5000.csv"
OUT = ROOT / "runs/full"
CONFIG = json.loads((ROOT / "configs/full.json").read_text(encoding="utf-8"))
if "RUN_OPTIONS" in globals():
    DATA = RUN_OPTIONS.data
    OUT = RUN_OPTIONS.output
    CONFIG = json.loads(RUN_OPTIONS.config.read_text(encoding="utf-8"))
    if RUN_OPTIONS.skip_encoder:
        CONFIG["run_encoder"] = False
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["MultinomialNB", "ComplementNB", "LogisticRegression", "LinearSVC", "SGDClassifier"]
ASPECTS = ["plot", "character", "worldbuilding", "writing", "emotion"]
LABELS = ASPECTS + ["unspecified"]
KOREAN = ["서사·전개", "캐릭터", "세계관·설정", "문체·표현", "감정·여운", "구체적 요소 없음"]
SCORE_KEYS = [
    "acc",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "micro_f1",
    "samples_f1",
    "hamming_loss",
    "sample_jaccard",
    "mean_score",
]

print("결과 저장 폴더:", OUT.resolve())


# %% 9
def save_csv(name, frame):
    frame.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def save_json(name, obj):
    (OUT / name).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip()


@lru_cache(maxsize=20000)
def word_tokens(text):
    return tuple(re.findall(r"[가-힣A-Za-z0-9]+", normalize(text).lower()))


kiwi = None


@lru_cache(maxsize=20000)
def morph_tokens(text):
    global kiwi
    if kiwi is None:
        from kiwipiepy import Kiwi

        kiwi = Kiwi()
    return tuple(
        t.form.lower() for t in kiwi.tokenize(normalize(text)) if not t.tag.startswith("S")
    )


fonts = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(
    (
        x
        for x in ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic", "NanumSquare"]
        if x in fonts
    ),
    None,
)
if FONT:
    plt.rcParams["font.family"] = FONT
plt.rcParams["axes.unicode_minus"] = False
save_json("config.json", CONFIG)

# %% 11
raw = pd.read_csv(DATA, encoding="utf-8-sig").fillna("")
required = {
    "review_id",
    "family_id",
    "review_text",
    "split",
    "is_synthetic",
    "generation_method",
    *LABELS,
}
assert required.issubset(raw.columns)
assert raw.review_id.is_unique
raw["review_text"] = raw.review_text.map(normalize)
empty_count = int(raw.review_text.eq("").sum())
data = raw.loc[raw.review_text.ne("")].copy()
assert (
    not data.groupby("review_text")[LABELS + ["family_id", "split"]].nunique().gt(1).any().any()
), "중복 문장에 라벨 또는 그룹 충돌"
duplicate_count = int(data.review_text.duplicated().sum())
data = data.drop_duplicates("review_text").reset_index(drop=True)
assert data[LABELS].isin([0, 1]).all().all()
assert data.unspecified.eq(data[ASPECTS].sum(axis=1).eq(0).astype(int)).all()
assert data.groupby("family_id").split.nunique().max() == 1
assert data.groupby("split").size().to_dict() == {"train": 4000, "valid": 500, "test": 500}

augmented = data.family_id.str.startswith("AUGF")
assert int(augmented.sum()) == 2500 and data.loc[augmented, "split"].eq("train").all()
base_train = data.loc[data.split.eq("train") & ~augmented].reset_index(drop=True)
new_train = data.loc[augmented].reset_index(drop=True)
valid = data.loc[data.split.eq("valid")].reset_index(drop=True)
test = data.loc[data.split.eq("test")].reset_index(drop=True)

splitter = GroupShuffleSplit(
    n_splits=1, test_size=CONFIG["calibration_fraction"], random_state=CONFIG["seed"]
)
fit_idx, cal_idx = next(splitter.split(base_train, groups=base_train.family_id))
fit_base = base_train.iloc[fit_idx].reset_index(drop=True)
calibration = base_train.iloc[cal_idx].reset_index(drop=True)
fit_full = pd.concat([fit_base, new_train], ignore_index=True)
sets = {
    "base": fit_base,
    "full": fit_full,
    "calibration": calibration,
    "valid": valid,
    "test": test,
}
for left, right in [
    (fit_full, calibration),
    (fit_full, valid),
    (fit_full, test),
    (calibration, valid),
    (calibration, test),
    (valid, test),
]:
    assert set(left.family_id).isdisjoint(right.family_id)
    assert set(left.review_text).isdisjoint(right.review_text)
for key in ["base", "full"]:
    assert (sets[key][ASPECTS].nunique() == 2).all()

summary = pd.DataFrame(
    [
        {"split": k, "rows": len(v), "families": v.family_id.nunique(), **v[LABELS].sum().to_dict()}
        for k, v in sets.items()
    ]
)
for k, v in sets.items():
    save_csv(f"{k}.csv", v)
save_csv("split_summary.csv", summary)
save_json(
    "data_manifest.json",
    {
        "source": DATA.name,
        "sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "rows": len(data),
        "empty_removed": empty_count,
        "duplicates_removed": duplicate_count,
        "augmentation": "학습 전용 신규 문구 조합, 독립 사람 검토 없음",
        "generation_methods": data.generation_method.value_counts().to_dict(),
    },
)
display(summary)

save_csv("train.csv", data.loc[data.split.eq("train")])


# %% 13
@lru_cache(maxsize=24)
def get_vocab(data_key, mode, minimum):
    tokenize = morph_tokens if mode == "morph" else word_tokens
    counts = Counter(t for text in sets[data_key].review_text for t in tokenize(text))
    return {
        "<UNK>": 0,
        **{t: i for i, t in enumerate(sorted(t for t, n in counts.items() if n >= minimum), 1)},
    }


def encode_words(texts, mode, vocabulary):
    tokenize = morph_tokens if mode == "morph" else word_tokens
    return [
        " ".join(t if t in vocabulary else "UNK_TOKEN" for t in tokenize(text)) or "UNK_TOKEN"
        for text in texts
    ]


vocab = get_vocab("base", "word", 2)
save_json("vocab.json", vocab)
print("기본 학습 어휘:", len(vocab))
base_counts = Counter(t for text in fit_base.review_text for t in word_tokens(text))
save_json("token_counts.json", dict(sorted(base_counts.items())))
examples = [
    {
        "review": text,
        "tokens": list(word_tokens(text)),
        "ids": [vocab.get(t, 0) for t in word_tokens(text)],
    }
    for text in valid.review_text.head(5)
]
save_json("token_examples.json", examples)
print("최소 빈도 2 / UNK ID 0 / 단어 어휘는 base fit에서만 구축")

valid_tokens = [t for text in valid.review_text for t in word_tokens(text)]
unknown_count = sum(t not in vocab for t in valid_tokens)
save_json(
    "vocabulary_summary.json",
    {
        "size_including_UNK": len(vocab),
        "min_frequency": 2,
        "UNK_ID": 0,
        "validation_tokens": len(valid_tokens),
        "validation_unknown_tokens": unknown_count,
        "validation_unknown_rate": unknown_count / max(1, len(valid_tokens)),
    },
)
print(f"검증 미등록어 비율: {unknown_count / max(1, len(valid_tokens)):.2%}")


# %% 14
feature_cache = OrderedDict()
FEATURE_KEYS = [
    "feature",
    "min_frequency",
    "word_ngram",
    "char_ngram",
    "char_weight",
    "sublinear_tf",
    "norm",
    "use_idf",
]


def transform_features(texts, bundle):
    matrices = []
    if bundle.get("word_vectorizer") is not None:
        encoded = encode_words(texts, bundle["word_mode"], bundle["vocab"])
        matrices.append(bundle["word_vectorizer"].transform(encoded))
    if bundle.get("char_vectorizer") is not None:
        matrices.append(
            bundle["char_vectorizer"].transform([normalize(t) for t in texts])
            * bundle["char_weight"]
        )
    return matrices[0] if len(matrices) == 1 else hstack(matrices, format="csr")


def get_features(data_key, spec):
    key = (data_key, *(spec[k] for k in FEATURE_KEYS))
    if key in feature_cache:
        feature_cache.move_to_end(key)
        return feature_cache[key]

    texts = sets[data_key].review_text.tolist()
    mode = spec["feature"]
    bundle = {
        "word_vectorizer": None,
        "char_vectorizer": None,
        "vocab": None,
        "char_weight": spec["char_weight"],
    }
    common = dict(
        norm=spec["norm"],
        sublinear_tf=spec["sublinear_tf"],
        use_idf=spec["use_idf"],
        lowercase=False,
    )
    if mode != "char":
        word_mode = "morph" if mode.startswith("morph") else "word"
        vocabulary = get_vocab(data_key, word_mode, spec["min_frequency"])
        vec = TfidfVectorizer(
            tokenizer=str.split, token_pattern=None, ngram_range=(1, spec["word_ngram"]), **common
        )
        vec.fit(encode_words(texts, word_mode, vocabulary))
        bundle.update(word_vectorizer=vec, word_mode=word_mode, vocab=vocabulary)
    if "char" in mode:
        lo, hi = map(int, spec["char_ngram"].split("-"))
        vec = TfidfVectorizer(
            analyzer="char", ngram_range=(lo, hi), min_df=spec["min_frequency"], **common
        )
        vec.fit(texts)
        bundle["char_vectorizer"] = vec

    matrices = tuple(
        transform_features(frame.review_text.tolist(), bundle)
        for frame in [sets[data_key], calibration, valid]
    )
    feature_cache[key] = (*matrices, bundle)
    if len(feature_cache) > CONFIG["cache_size"]:
        feature_cache.popitem(last=False)
    return feature_cache[key]


# %% 16
def complete_labels(pred):
    pred = np.asarray(pred, dtype=int)
    return np.column_stack([pred, (pred.sum(axis=1) == 0).astype(int)])


def divide(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.zeros(a.shape, dtype=float), where=b != 0)


def metrics(actual, predicted):
    a, p = np.asarray(actual, bool), np.asarray(predicted, bool)
    tp = (a & p).sum(axis=0)
    fp = (~a & p).sum(axis=0)
    fn = (a & ~p).sum(axis=0)
    row_tp = (a & p).sum(axis=1)
    row_a, row_p = a.sum(axis=1), p.sum(axis=1)
    result = {
        "acc": (a == p).all(axis=1).mean(),
        "macro_precision": divide(tp, tp + fp).mean(),
        "macro_recall": divide(tp, tp + fn).mean(),
        "macro_f1": divide(2 * tp, 2 * tp + fp + fn).mean(),
        "micro_f1": float(divide(2 * tp.sum(), 2 * tp.sum() + fp.sum() + fn.sum())),
        "samples_f1": divide(2 * row_tp, row_a + row_p).mean(),
        "hamming_loss": (a != p).mean(),
        "sample_jaccard": divide(row_tp, row_a + row_p - row_tp).mean(),
    }
    result["mean_score"] = np.mean(
        [result[k] for k in ["acc", "macro_f1", "micro_f1", "samples_f1"]]
    )
    return {k: float(v) for k, v in result.items()}


def y(frame, cols=LABELS):
    return frame[cols].to_numpy(dtype=int)


def model_scores_raw(model, matrix):
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(matrix)), 0.5, CONFIG["threshold_grid"]
    return np.asarray(model.decision_function(matrix)), 0.0, CONFIG["decision_grid"]


def threshold_predict(scores, thresholds):
    return complete_labels(scores > np.asarray(thresholds))


def calibrate(model, x_cal):
    scores, default, grid = model_scores_raw(model, x_cal)
    actual = y(calibration)
    thresholds = np.full(len(ASPECTS), default, dtype=float)
    best = metrics(actual, threshold_predict(scores, thresholds))["mean_score"]
    # Coordinate search on the independent calibration subset, never on validation/test.
    for _ in range(2):
        for j in range(len(ASPECTS)):
            for t in grid:
                candidate = thresholds.copy()
                candidate[j] = t
                value = metrics(actual, threshold_predict(scores, candidate))["mean_score"]
                if value > best + 1e-12:
                    thresholds, best = candidate, value
    return thresholds


def predict_matrix(model, matrix, thresholds):
    if thresholds is None:
        return complete_labels(model.predict(matrix))
    scores, _, _ = model_scores_raw(model, matrix)
    return threshold_predict(scores, thresholds)


# %% 18
STAGES = [
    ("A_baseline", "base", ["word"], False, CONFIG["control_trials_per_model"]),
    ("B_threshold", "base", ["word"], True, CONFIG["control_trials_per_model"]),
    ("C_morph", "base", ["word", "morph"], True, CONFIG["control_trials_per_model"]),
    (
        "D_char",
        "base",
        ["word", "morph", "char", "word_char", "morph_char"],
        True,
        CONFIG["control_trials_per_model"],
    ),
    (
        "E_augmented",
        "full",
        ["word", "morph", "char", "word_char", "morph_char"],
        True,
        CONFIG["trials_per_model"],
    ),
]


def suggest_spec(trial, name, options):
    pname, bounds = (
        ("alpha", CONFIG["nb_alpha"])
        if name.endswith("NB")
        else (
            ("alpha", CONFIG["sgd_alpha"]) if name == "SGDClassifier" else ("C", CONFIG["linear_C"])
        )
    )
    feature = trial.suggest_categorical("feature", options)
    return {
        "model": name,
        "parameter_name": pname,
        "parameter": trial.suggest_float(pname, *bounds, log=True),
        "feature": feature,
        "min_frequency": trial.suggest_categorical("min_frequency", CONFIG["min_frequency"]),
        "word_ngram": (
            trial.suggest_categorical("word_ngram", CONFIG["word_ngrams"])
            if feature != "char"
            else 1
        ),
        "char_ngram": (
            trial.suggest_categorical("char_ngram", CONFIG["char_ngrams"])
            if "char" in feature
            else "2-4"
        ),
        "char_weight": (
            trial.suggest_categorical("char_weight", CONFIG["char_weight"])
            if feature in ["word_char", "morph_char"]
            else 1.0
        ),
        "sublinear_tf": trial.suggest_categorical("sublinear_tf", CONFIG["sublinear_tf"]),
        "norm": trial.suggest_categorical("norm", CONFIG["norm"]),
        "use_idf": trial.suggest_categorical("use_idf", CONFIG["use_idf"]),
        "class_weight": (
            trial.suggest_categorical("class_weight", CONFIG["class_weight"])
            if not name.endswith("NB")
            else None
        ),
        "loss": (
            trial.suggest_categorical("loss", CONFIG["sgd_loss"])
            if name == "SGDClassifier"
            else None
        ),
    }


def make_model(spec):
    name, value = spec["model"], spec["parameter"]
    common = dict(class_weight=spec.get("class_weight"), random_state=CONFIG["seed"])
    if name == "MultinomialNB":
        model = MultinomialNB(alpha=value)
    elif name == "ComplementNB":
        model = ComplementNB(alpha=value)
    elif name in ["LogisticRegression", "KoSRoBERTa+LR"]:
        model = LogisticRegression(C=value, max_iter=CONFIG["max_iter"]["logistic"], **common)
    elif name == "LinearSVC":
        model = LinearSVC(C=value, max_iter=CONFIG["max_iter"]["svc"], **common)
    else:
        model = SGDClassifier(
            alpha=value,
            loss=spec["loss"],
            max_iter=CONFIG["max_iter"]["sgd"],
            tol=CONFIG["sgd_tol"],
            **common,
        )
    return OneVsRestClassifier(model)


def fit_model(spec, matrix, actual):
    model = make_model(spec)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(matrix, actual)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, converged


# %% 20
def key(row):
    return (row["mean_score"], row["macro_f1"], row["acc"], -row["run"])


history, checkpoints, best_by_stage, best_by_model = [], [], {}, {}


def evaluate_trial(spec, data_key, use_threshold):
    x_fit, x_cal, x_valid, features = get_features(data_key, spec)
    model, converged = fit_model(spec, x_fit, y(sets[data_key], ASPECTS))
    if not converged:
        return None, None
    thresholds = calibrate(model, x_cal) if use_threshold else None
    prediction = predict_matrix(model, x_valid, thresholds)
    bundle = {
        "model": model,
        "features": features,
        "thresholds": thresholds,
        "spec": spec,
        "labels": LABELS,
        "kind": "tfidf",
    }
    return metrics(y(valid), prediction), bundle


def record(stage, run, spec, values, bundle):
    row = {
        "stage": stage,
        "run": run,
        **spec,
        "status": "complete" if values else "nonconverged",
        **(values or {}),
    }
    row["thresholds"] = (
        json.dumps(bundle["thresholds"].tolist())
        if bundle and bundle["thresholds"] is not None
        else None
    )
    history.append(row)
    if values is None:
        return
    mk = (stage, spec["model"])
    if mk not in best_by_model or key(row) > key(best_by_model[mk]):
        best_by_model[mk] = row.copy()
    if stage not in best_by_stage or key(row) > key(best_by_stage[stage]):
        best_by_stage[stage] = row.copy()
        joblib.dump({**bundle, "selected": row}, OUT / f"best_{stage}.joblib")


def checkpoint(stage, run, total):
    if run % CONFIG["checkpoint_interval"] == 0 or run == total:
        leader = best_by_stage.get(stage)
        if leader:
            checkpoints.append({**leader, "completed": run, "best_run": leader["run"]})
            if run % CONFIG["print_interval"] == 0 or run == total:
                print(
                    f"{stage} | {run}/{total} | "
                    f"최고 평균 {leader['mean_score']:.4f} | {leader['model']}"
                )
        save_csv("experiments.csv", pd.DataFrame(history))
        save_csv("checkpoints.csv", pd.DataFrame(checkpoints))


# %% 22
history, checkpoints, best_by_stage, best_by_model = [], [], {}, {}
for stage, data_key, options, use_threshold, rounds in STAGES:
    feature_cache.clear()
    studies = {
        name: optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=CONFIG["seed"] + i, n_startup_trials=CONFIG["startup_trials"]
            ),
        )
        for i, name in enumerate(MODELS)
    }
    # 동일한 기준 NB 설정을 각 단계의 탐색 예산에 포함합니다.
    for ngram in [1, 2]:
        studies["MultinomialNB"].enqueue_trial(
            {
                "feature": "word",
                "alpha": 1.0,
                "min_frequency": 2,
                "word_ngram": ngram,
                "sublinear_tf": False,
                "norm": "l2",
                "use_idf": True,
            }
        )
    total = len(MODELS) * rounds
    run = 0
    for _ in range(rounds):
        for name, study in studies.items():
            run += 1
            trial = study.ask()
            spec = suggest_spec(trial, name, options)
            values, bundle = evaluate_trial(spec, data_key, use_threshold)
            if values is None:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
            else:
                study.tell(trial, values["mean_score"])
            record(stage, run, spec, values, bundle)
            checkpoint(stage, run, total)
    assert run == total
    assert stage in best_by_stage, f"{stage}에 성공한 실험 없음"
feature_cache.clear()

# %% 24
encoder = None


def get_encoder():
    global encoder
    if encoder is None:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(CONFIG["encoder_name"], revision=CONFIG["encoder_revision"])
    return encoder


def embed(texts):
    return get_encoder().encode(
        list(texts),
        batch_size=CONFIG["encoder_batch_size"],
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )


if CONFIG["run_encoder"]:
    stage = "F_pretrained"
    x_fit, x_cal, x_valid = [embed(f.review_text) for f in [fit_full, calibration, valid]]
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=CONFIG["seed"], n_startup_trials=CONFIG["startup_trials"]
        ),
    )
    for run in range(1, CONFIG["encoder_trials"] + 1):
        trial = study.ask()
        spec = {
            "model": "KoSRoBERTa+LR",
            "parameter_name": "C",
            "parameter": trial.suggest_float("C", *CONFIG["linear_C"], log=True),
            "class_weight": trial.suggest_categorical("class_weight", CONFIG["class_weight"]),
            "use_threshold": trial.suggest_categorical("use_threshold", [True, False]),
            "feature": "pretrained",
        }
        model, converged = fit_model(spec, x_fit, y(fit_full, ASPECTS))
        if converged:
            thresholds = calibrate(model, x_cal) if spec["use_threshold"] else None
            values = metrics(y(valid), predict_matrix(model, x_valid, thresholds))
            bundle = {
                "kind": "encoder",
                "model": model,
                "encoder_name": CONFIG["encoder_name"],
                "thresholds": thresholds,
                "labels": LABELS,
                "spec": spec,
            }
            study.tell(trial, values["mean_score"])
        else:
            values, bundle = None, None
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
        record(stage, run, spec, values, bundle)
        checkpoint(stage, run, CONFIG["encoder_trials"])
    assert stage in best_by_stage
else:
    print("사전학습 인코더 실험 생략")

# %% 26
experiments = pd.DataFrame(history)
completed = experiments.loc[experiments.status.eq("complete")].copy()


def ranked(frame):
    return frame.sort_values(
        ["mean_score", "macro_f1", "acc", "run"], ascending=[False, False, False, True]
    )


common_budget = min(CONFIG["control_trials_per_model"], CONFIG["trials_per_model"]) * len(MODELS)
comparison_rows = []
for stage, _, _, _, _ in STAGES:
    part = completed.loc[completed.stage.eq(stage) & completed.run.le(common_budget)]
    assert not part.empty
    comparison_rows.append({**ranked(part).iloc[0].to_dict(), "budget": common_budget})
comparison = pd.DataFrame(comparison_rows)
comparison["gain_vs_baseline_pp"] = (comparison.mean_score - comparison.mean_score.iloc[0]) * 100
comparison["gain_vs_previous_pp"] = comparison.mean_score.diff() * 100
save_csv("stage_comparison.csv", comparison)
display(
    comparison[
        ["stage", "budget", "model", "feature"]
        + SCORE_KEYS
        + ["gain_vs_baseline_pp", "gain_vs_previous_pp"]
    ].round(4)
)

stage_final = ranked(pd.DataFrame(best_by_stage.values()))
save_csv("stage_final_scores.csv", stage_final)
model_table = ranked(pd.DataFrame(best_by_model.values()))
model_table = model_table.loc[model_table.stage.isin(["E_augmented", "F_pretrained"])].reset_index(
    drop=True
)
model_table.insert(0, "rank", range(1, len(model_table) + 1))
save_csv("model_scores.csv", model_table)
display(model_table[["rank", "model", "feature", "parameter"] + SCORE_KEYS].round(5))

best = stage_final.iloc[0].to_dict()
selected = joblib.load(OUT / f"best_{best['stage']}.joblib")
joblib.dump(selected, OUT / "best_model.joblib")
save_json("selection.json", selected["selected"])
if selected["kind"] == "tfidf" and selected["features"].get("vocab") is not None:
    save_json("selected_vocab.json", selected["features"]["vocab"])
print(f"최고 모델: {best['model']} | {best['stage']} | 검증 평균 {best['mean_score']:.4f}")
print("임계값:", selected["thresholds"])

# %% 28
expanded = completed.loc[completed.stage.eq("E_augmented")]
max_budget = CONFIG["trials_per_model"] * len(MODELS)
marks = sorted(set(range(common_budget, max_budget + 1, common_budget)) | {max_budget})
budget_comparison = pd.DataFrame(
    [{**ranked(expanded.loc[expanded.run.le(b)]).iloc[0].to_dict(), "budget": b} for b in marks]
)
budget_comparison["gain_vs_first_pp"] = (
    budget_comparison.mean_score - budget_comparison.mean_score.iloc[0]
) * 100
save_csv("budget_comparison.csv", budget_comparison)
display(budget_comparison[["budget", "model", "mean_score", "gain_vs_first_pp"]].round(5))

fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(comparison.stage, comparison.mean_score)
ax.set(ylim=(0, 1), ylabel="Validation mean", title=f"Equal search budget: {common_budget} trials")
ax.tick_params(axis="x", rotation=20)
fig.tight_layout()
fig.savefig(OUT / "stage_comparison.png", dpi=160)
# 그래프는 PNG로 저장합니다.
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 4))
for stage, part in pd.DataFrame(checkpoints).groupby("stage", sort=False):
    ax.plot(part.completed, part.mean_score, label=stage)
ax.set(xlabel="Trials within stage", ylabel="Best validation mean", title="Optimization progress")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "optimization_progress.png", dpi=160)
# 그래프는 PNG로 저장합니다.
plt.close(fig)


# %% 30
def predict_reviews(texts, bundle=None):
    bundle = selected if bundle is None else bundle
    if bundle["kind"] == "encoder":
        matrix = embed(texts)
    else:
        matrix = transform_features(list(texts), bundle["features"])
    return predict_matrix(bundle["model"], matrix, bundle["thresholds"])


baseline = joblib.load(OUT / "best_A_baseline.joblib")
base_pred = predict_reviews(test.review_text, baseline)
best_prediction = predict_reviews(test.review_text, selected)
actual = y(test)
test_table = pd.DataFrame(
    [
        {"model": "A_baseline", **metrics(actual, base_pred)},
        {"model": best["model"], "stage": best["stage"], **metrics(actual, best_prediction)},
    ]
)
save_csv("test_metrics.csv", test_table)
display(test_table.round(5))

cm = multilabel_confusion_matrix(actual, best_prediction)
rows = []
for label, (tn, fp, fn, tp) in zip(KOREAN, cm.reshape(-1, 4)):
    rows.append(
        {
            "label": label,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "precision": float(divide(tp, tp + fp)),
            "recall": float(divide(tp, tp + fn)),
            "f1": float(divide(2 * tp, 2 * tp + fp + fn)),
        }
    )
class_table = pd.DataFrame(rows)
save_csv("class_metrics.csv", class_table)
display(class_table.round(4))


def label_text(row):
    return ";".join(label for label, flag in zip(KOREAN, row) if flag)


records = test[["review_id", "family_id", "review_text"]].copy()
records["actual"] = [label_text(r) for r in actual]
records["prediction"] = [label_text(r) for r in best_prediction]
records["correct"] = (actual == best_prediction).all(axis=1)
save_csv("test_predictions.csv", records)
errors = records.loc[~records.correct]
representatives = errors.drop_duplicates("family_id")
error_examples = pd.concat([representatives, errors.drop(representatives.index)]).head(10).copy()
notes = json.loads((ROOT / "docs/error_notes.json").read_text(encoding="utf-8"))


def explain_error(row):
    note = notes.get(row.review_id)
    if note and note["actual"] == row.actual and note["prediction"] == row.prediction:
        return note["possible_cause"]
    return "기록된 모델과 다른 오답입니다. 문장의 평가 대상과 정답 라벨을 다시 검토해야 합니다."


error_examples["possible_cause"] = error_examples.apply(explain_error, axis=1)
save_csv("error_analysis.csv", error_examples)
display(error_examples)

# Fixed rubric comparison. B and C differ only in the added bigram feature.
reference_rows = []
common_label_set = np.array(Counter(map(tuple, y(fit_base))).most_common(1)[0][0])
for split_name, frame in [("valid", valid), ("test", test)]:
    prediction = np.tile(common_label_set, (len(frame), 1))
    reference_rows.append(
        {"model": "A_majority_set", "split": split_name, **metrics(y(frame), prediction)}
    )
for label, ngram in [("B_NB_unigram", (1, 1)), ("C_NB_unigram_bigram", (1, 2))]:
    vectorizer = TfidfVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        ngram_range=ngram,
        norm="l2",
        use_idf=True,
        sublinear_tf=False,
    )
    matrix = vectorizer.fit_transform(encode_words(fit_base.review_text, "word", vocab))
    reference = OneVsRestClassifier(MultinomialNB(alpha=1.0)).fit(matrix, y(fit_base, ASPECTS))
    for split_name, frame in [("valid", valid), ("test", test)]:
        matrix = vectorizer.transform(encode_words(frame.review_text, "word", vocab))
        prediction = complete_labels(reference.predict(matrix))
        reference_rows.append(
            {"model": label, "split": split_name, **metrics(y(frame), prediction)}
        )
save_csv("controlled_abc.csv", pd.DataFrame(reference_rows))
display(pd.DataFrame(reference_rows).round(4))


# Evaluation summary is data output in section 8, not automatic report writing.
selected_test = metrics(actual, best_prediction)
base_test = metrics(actual, base_pred)
summary_payload = {
    "selected": selected["selected"],
    "test": selected_test,
    "baseline_test": base_test,
    "attempted_trials": len(experiments),
    "completed_trials": len(completed),
    "stage_comparison": comparison.to_dict(orient="records"),
    "budget_comparison": budget_comparison.to_dict(orient="records"),
}
save_json("summary.json", summary_payload)
print(f"전체 {len(experiments)}회 시도 / {len(completed)}회 성공")

# %% 32
new_reviews = [
    "사건의 단서가 마지막에 모두 연결되어 좋았어요.",
    "주인공과 조연의 관계가 갑자기 바뀌어서 아쉬웠습니다.",
    "마법의 제한이 일관되고 문장도 간결했습니다.",
    "읽고 나서 한동안 마음이 먹먹했어요.",
    "다음 화도 읽어 보겠습니다.",
]
demo = pd.DataFrame(
    {"review": new_reviews, "prediction": [label_text(r) for r in predict_reviews(new_reviews)]}
)
save_csv("new_inputs.csv", demo)
display(demo)
