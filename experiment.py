"""Train and evaluate SMS classifiers, then save the selected models and figures."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score, ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from text_features import Analyzer, normalize

ROOT = Path(__file__).resolve().parent
SEED = 42


def load_data(path):
    raw = [line.split("\t", 1) for line in path.read_text(encoding="utf-8-sig").split("\n") if line.strip()]
    grouped = {}
    for label, message in raw:
        grouped.setdefault(normalize(message), set()).add(label)
    clean = [(message, int("spam" in labels)) for message, labels in grouped.items()
             if message and len(labels) == 1]
    messages, labels = zip(*clean)
    return messages, labels, {
        "raw": dict(Counter(label for label, _ in raw)),
        "clean": dict(Counter("spam" if label else "ham" for label in labels)),
        "conflicting_groups_removed": sum(len(labels) > 1 for labels in grouped.values()),
    }


def candidates():
    weights = [None, "balanced"]
    return {
        "Majority baseline": (DummyClassifier(strategy="most_frequent"), {}),
        "Multinomial Naive Bayes": (MultinomialNB(), {"alpha": [0.1, 0.5, 1.0]}),
        "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=SEED),
                                {"C": [0.5, 2, 8], "class_weight": weights}),
        "Linear SVM": (LinearSVC(random_state=SEED), {"C": [0.25, 1, 4], "class_weight": weights}),
        "K-Nearest Neighbors": (KNeighborsClassifier(metric="cosine", algorithm="brute"),
                                {"n_neighbors": [3, 7, 15], "weights": ["uniform", "distance"]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                          {"max_depth": [15, None], "class_weight": weights}),
        "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=SEED),
                          {"max_depth": [25, None], "class_weight": weights}),
        "AdaBoost": (AdaBoostClassifier(random_state=SEED), {"n_estimators": [50, 100]}),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=SEED),
                              {"n_estimators": [50, 100]}),
    }


def evaluate(model, messages, labels):
    predicted = model.predict(messages)
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    tn, fp = matrix[0]
    return {
        "accuracy": accuracy_score(labels, predicted),
        "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted, zero_division=0),
        "f1": f1_score(labels, predicted, zero_division=0),
        "mcc": matthews_corrcoef(labels, predicted),
        "ham_fpr": float(fp / (tn + fp)),
        "confusion_matrix": matrix.tolist(),
    }


def token_weights(model):
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    return vectorizer.get_feature_names_out(), classifier.coef_[0]


def explain(model, message):
    features, coefficients = token_weights(model)
    row = model.named_steps["tfidf"].transform([message])
    intercept = float(model.named_steps["classifier"].intercept_[0])
    contributions = [(features[index], float(value * coefficients[index]))
                     for index, value in zip(row.indices, row.data)]
    contributions.sort(key=lambda item: abs(item[1]), reverse=True)
    return {
        "intercept": intercept,
        "contributions": contributions,
        "reconstructed_score": intercept + sum(value for _, value in contributions),
        "decision_score": float(model.decision_function([message])[0]),
    }


def save_figures(output, train_x, train_y, rows, winner):
    colors = ["#326978", "#b34f32"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, name, color in zip([0, 1], ["Ham", "Spam"], colors):
        lengths = [len(x) for x, y in zip(train_x, train_y) if y == label]
        axes[0].bar(name, len(lengths), color=color)
        axes[1].hist(lengths, bins=np.arange(0, max(map(len, train_x)) + 26, 25),
                     histtype="step", density=True, label=name, color=color)
    axes[0].set(title="Training class counts", ylabel="Messages")
    axes[1].set(title="Training message lengths", xlabel="Characters after normalization", ylabel="Density")
    axes[1].legend()
    save(fig, output / "training-distributions.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, name, axis, color in zip([0, 1], ["Ham", "Spam"], axes, colors):
        counts = Counter(word for x, y in zip(train_x, train_y) if y == label
                         for word in re.findall(r"(?u)\b\w{2,}\b", x)
                         if word not in ENGLISH_STOP_WORDS)
        terms, frequencies = zip(*reversed(counts.most_common(12)))
        axis.barh(terms, frequencies, color=color)
        axis.set(title=f"{name} training terms", xlabel="Occurrences")
    save(fig, output / "training-terms.png")

    ordered = sorted(rows, key=lambda row: row["cv_f1"])
    y = np.arange(len(ordered))
    fig, axis = plt.subplots(figsize=(10, 6))
    axis.barh(y - 0.18, [r["test"]["accuracy"] for r in ordered], 0.34, label="Test accuracy", color=colors[0])
    axis.barh(y + 0.18, [r["test"]["f1"] for r in ordered], 0.34, label="Test spam F1", color=colors[1])
    axis.set(yticks=y, yticklabels=[r["model"] for r in ordered], xlabel="Held-out score", xlim=(0, 1))
    axis.legend(loc="lower right")
    save(fig, output / "model-comparison.png")

    fig, axis = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(np.array(winner["test"]["confusion_matrix"]),
                           display_labels=["Ham", "Spam"]).plot(ax=axis, colorbar=False, cmap="Blues")
    axis.set_title(winner["model"])
    save(fig, output / "confusion-matrix.png")


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train(data, output, jobs):
    output.mkdir(parents=True, exist_ok=True)
    x, y, stats = load_data(data)
    train_x, test_x, train_y, test_y = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    models = candidates()
    for label, analyzer in {
        "Linear SVM + stop words": Analyzer(remove_stop=True),
        "Linear SVM + stemming": Analyzer(stem=True),
        "Linear SVM + both": Analyzer(remove_stop=True, stem=True),
    }.items():
        estimator, params = candidates()["Linear SVM"]
        models[label] = (estimator, params | {"tfidf__analyzer": [analyzer]})

    fitted = {}
    rows = []
    for name, (classifier, grid) in models.items():
        print(f"Training {name}", flush=True)
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(analyzer=Analyzer(), min_df=2)),
            ("classifier", classifier),
        ])
        params = {key if "__" in key else f"classifier__{key}": value for key, value in grid.items()}
        search = GridSearchCV(pipeline, params, cv=cv, scoring="f1", n_jobs=jobs, error_score="raise")
        search.fit(train_x, train_y)
        fitted[name] = search.best_estimator_
        rows.append({"model": name, "cv_f1": search.best_score_,
                     "parameters": {key: repr(value) for key, value in search.best_params_.items()}})

    winner = max(rows, key=lambda row: row["cv_f1"])
    linear = max((row for row in rows if row["model"].startswith(("Linear SVM", "Logistic"))),
                 key=lambda row: row["cv_f1"])
    for row in rows:
        row["test"] = evaluate(fitted[row["model"]], test_x, test_y)
    model, companion = fitted[winner["model"]], fitted[linear["model"]]
    joblib.dump({"model": model, "linear": companion, "name": winner["model"],
                 "linear_name": linear["model"]}, output / "classifier.joblib", compress=3)
    terms, weights = token_weights(companion)
    order = np.argsort(weights)
    stats.update(train_size=len(train_y), test_size=len(test_y), selected=winner["model"],
                 explanation_model=linear["model"], rows=rows,
                 ham_terms=[(terms[i], float(weights[i])) for i in order[:12]],
                 spam_terms=[(terms[i], float(weights[i])) for i in order[-1:-13:-1]])
    examples = ["Please call me when you get home.", "Congratulations! Claim your free cash prize now."]
    stats["examples"] = [{"message": msg, **explain(companion, msg)} for msg in examples]
    for example in stats["examples"]:
        assert np.isclose(example["reconstructed_score"], example["decision_score"])
    (output / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    save_figures(output, train_x, train_y, rows, winner)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "SMSSpamCollection")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    train(args.data, args.output, args.jobs)
