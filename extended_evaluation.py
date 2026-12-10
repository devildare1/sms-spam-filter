"""Reproduce the held-out intervals, nested repeated CV, and external evaluation."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from experiment import ROOT, SEED, candidates, load_data
from text_features import Analyzer, normalize


def external_data(path, uci):
    seen, messages, groups = set(uci), [], []
    counts = Counter()
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            counts["source_rows"] += 1
            if row["language"] != "English":
                continue
            counts["english_rows"] += 1
            message = normalize(row["text"])
            if not message:
                counts["empty"] += 1
            elif message in seen:
                counts["duplicates_or_uci_matches"] += 1
            else:
                seen.add(message)
                messages.append(message)
                groups.append(row["scam_type"] or "unclassified")
    return messages, groups, dict(counts)


def embed(messages, assets):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(assets / "tokenizer.json"))
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=256)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(assets / "model.onnx"), options, providers=["CPUExecutionProvider"])
    names = {item.name for item in session.get_inputs()}
    answer = []
    for start in range(0, len(messages), 48):
        encoded = tokenizer.encode_batch(messages[start:start + 48])
        mask = np.asarray([item.attention_mask for item in encoded], dtype=np.int64)
        inputs = dict(input_ids=np.asarray([item.ids for item in encoded], dtype=np.int64),
                      attention_mask=mask,
                      token_type_ids=np.asarray([item.type_ids for item in encoded], dtype=np.int64))
        hidden = session.run(["last_hidden_state"], {key: inputs[key] for key in names})[0]
        pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        answer.extend(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
    return np.asarray(answer, dtype=np.float32)


def configuration(name):
    if name == "MiniLM embeddings + logistic regression":
        return LogisticRegression(max_iter=2000, random_state=SEED), {
            "C": [0.5, 2, 8], "class_weight": [None, "balanced"]}
    if name == "Character TF-IDF + linear SVM":
        return make_pipeline(TfidfVectorizer(analyzer="char", min_df=2), LinearSVC(random_state=SEED)), {
            "tfidfvectorizer__ngram_range": [(3, 5), (2, 5)],
            "linearsvc__C": [0.25, 1, 4], "linearsvc__class_weight": [None, "balanced"]}
    stem = name == "Word TF-IDF + stemmed linear SVM"
    original = "Linear SVM" if stem else name
    classifier, grid = candidates()[original]
    return make_pipeline(TfidfVectorizer(analyzer=Analyzer(stem=stem), min_df=2), classifier), {
        f"{classifier.__class__.__name__.lower()}__{key}": values for key, values in grid.items()}


def measure(y, prediction):
    return dict(accuracy=accuracy_score(y, prediction),
                precision=precision_score(y, prediction, zero_division=0),
                recall=recall_score(y, prediction, zero_division=0),
                f1=f1_score(y, prediction, zero_division=0))


def intervals(y, prediction):
    counts = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    _, fp, fn, tp = counts
    # Drawing confusion-cell counts is equivalent to resampling paired rows.
    _, sampled_fp, sampled_fn, sampled_tp = np.random.default_rng(2026).multinomial(
        len(y), counts / len(y), size=10000).T
    denominator = 2*sampled_tp + sampled_fp + sampled_fn
    f1 = np.divide(2*sampled_tp, denominator, out=np.zeros_like(sampled_tp, dtype=float),
                   where=denominator > 0)
    return {
        "precision": wilson(tp, tp+fp),
        "recall": wilson(tp, tp+fn),
        "f1": np.quantile(f1, [0.025, 0.975]).tolist(),
    }


def wilson(successes, n):
    if not n:
        return [0.0, 1.0]
    z = 1.959963984540054
    p = successes / n
    center = (p + z*z / (2*n)) / (1 + z*z / n)
    margin = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return [max(0.0, center-margin), min(1.0, center+margin)]


def evaluate(external_path, assets, output):
    messages, y, data = load_data(ROOT / "data" / "SMSSpamCollection")
    external, groups, filtering = external_data(external_path, messages)
    x, y = np.asarray(messages), np.asarray(y)
    development, test = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=SEED)
    outer = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=2026)
                 .split(development, y[development]))
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name in ("Multinomial Naive Bayes", "Logistic Regression", "Linear SVM",
                 "Word TF-IDF + stemmed linear SVM", "Character TF-IDF + linear SVM",
                 "MiniLM embeddings + logistic regression"):
        print(name, flush=True)
        inputs, external_inputs = x, external
        if name.startswith("MiniLM"):
            inputs = embed(x.tolist(), assets)
            external_inputs = embed(external, assets)
        estimator, grid = configuration(name)
        search = GridSearchCV(estimator, grid, scoring="f1", cv=inner, n_jobs=3, error_score="raise")
        folds = []
        for train_idx, val_idx in outer:
            fit, val = development[train_idx], development[val_idx]
            search.fit(inputs[fit], y[fit])
            folds.append(measure(y[val], search.predict(inputs[val])))
        search.fit(inputs[development], y[development])
        prediction = search.predict(inputs[test])
        external_prediction = search.predict(external_inputs)
        caught = int(np.sum(external_prediction))
        rows.append(dict(name=name, parameters=search.best_params_, folds=folds, test=measure(y[test], prediction),
                         ci95=intervals(y[test], prediction),
                         confusion=confusion_matrix(y[test], prediction, labels=[0, 1]).tolist(),
                         external_caught=caught, external_recall=caught/len(external),
                         external_ci95=wilson(caught, len(external)),
                         external_caught_by_group=dict(Counter(g for g, p in zip(groups, external_prediction) if p))))
        output.write_text(json.dumps(dict(data=data, development_n=len(development), test_n=len(test),
                                          external_n=len(external), external_filtering=filtering,
                                          external_groups=dict(Counter(groups)), rows=rows), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "extended_metrics.json")
    args = parser.parse_args()
    evaluate(args.external, args.encoder, args.output)
