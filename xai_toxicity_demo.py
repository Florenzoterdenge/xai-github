from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from lime.lime_text import LimeTextExplainer

try:
    from anchor import anchor_text
except Exception:
    anchor_text = None


def load_data(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"Could not find dataset file: {data_path}")

    df = pd.read_csv(data_path)
    required = {"comment_text", "toxic"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df[["comment_text", "toxic"]].dropna().copy()
    df["toxic"] = df["toxic"].astype(int)
    return df


def train_pipeline(df: pd.DataFrame):
    X_train, X_test, y_train, y_test = train_test_split(
        df["comment_text"],
        df["toxic"],
        test_size=0.2,
        random_state=42,
        stratify=df["toxic"],
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=20000,
        min_df=1,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=2000, class_weight="balanced")
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "toxic_f1": float(f1_score(y_test, y_pred, pos_label=1)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred),
    }
    return vectorizer, model, X_train, X_test, y_train, y_test, metrics


def predict_proba_text(texts, vectorizer, model):
    return model.predict_proba(vectorizer.transform(texts))


def run_lime(sample_text: str, vectorizer, model, output_dir: Path):
    explainer = LimeTextExplainer(class_names=["non-toxic", "toxic"])
    explanation = explainer.explain_instance(
        sample_text,
        classifier_fn=lambda texts: predict_proba_text(texts, vectorizer, model),
        num_features=8,
        num_samples=1000,
    )
    weights = explanation.as_list(label=1)
    explanation.save_to_file(str(output_dir / "lime_explanation.html"))
    return weights


def run_anchors(sample_text: str, class_names, vectorizer, model):
    if anchor_text is None:
        return {
            "available": False,
            "message": "Install the package `anchor-exp` to run Anchors explanations."
        }

    explainer = anchor_text.AnchorText(
        nlp=lambda x: x.lower().split(),
        class_names=class_names,
    )

    explainer.fit(list(class_names), vectorizer.get_feature_names_out(), [])
    explanation = explainer.explain_instance(
        sample_text,
        classifier_fn=lambda texts: predict_proba_text(texts, vectorizer, model),
        threshold=0.90,
    )

    return {
        "available": True,
        "anchor": explanation.names(),
        "precision": float(explanation.precision()),
        "coverage": float(explanation.coverage()),
    }


def main():
    parser = argparse.ArgumentParser(description="Toxic comment XAI demo with LIME and Anchors")
    parser.add_argument(
        "--data_path",
        type=Path,
        default=Path("sample_data/jigsaw_sample.csv"),
        help="Path to a CSV file containing `comment_text` and `toxic` columns.",
    )
    parser.add_argument(
        "--sample_index",
        type=int,
        default=0,
        help="Index of the selected test instance to explain.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs"),
        help="Folder where explanation outputs will be written.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(args.data_path)
    vectorizer, model, X_train, X_test, y_train, y_test, metrics = train_pipeline(df)

    sample_index = min(args.sample_index, len(X_test) - 1)
    sample_text = X_test.iloc[sample_index]
    sample_true = int(y_test.iloc[sample_index])
    sample_pred = int(model.predict(vectorizer.transform([sample_text]))[0])
    sample_probs = model.predict_proba(vectorizer.transform([sample_text]))[0].tolist()

    lime_weights = run_lime(sample_text, vectorizer, model, args.output_dir)
    anchor_result = run_anchors(sample_text, ["non-toxic", "toxic"], vectorizer, model)

    summary = {
        "dataset_path": str(args.data_path),
        "metrics": metrics,
        "selected_example": {
            "text": sample_text,
            "true_label": sample_true,
            "predicted_label": sample_pred,
            "probabilities": sample_probs,
        },
        "lime": {
            "top_features": lime_weights,
            "html_file": str(args.output_dir / "lime_explanation.html"),
        },
        "anchors": anchor_result,
    }

    out_path = args.output_dir / "explanation_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Model performance ===")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"Toxic-class F1: {metrics['toxic_f1']:.3f}")
    print(f"Confusion matrix: {metrics['confusion_matrix']}")
    print(metrics["classification_report"])

    print("\n=== Selected example ===")
    print(sample_text)
    print(f"True label: {sample_true}")
    print(f"Predicted label: {sample_pred}")
    print(f"Probabilities [non-toxic, toxic]: {sample_probs}")

    print("\n=== LIME top features ===")
    for feature, weight in lime_weights:
        print(f"{feature}: {weight:.4f}")

    print("\n=== Anchors ===")
    if anchor_result.get("available"):
        print(f"Anchor: {anchor_result['anchor']}")
        print(f"Precision: {anchor_result['precision']:.3f}")
        print(f"Coverage: {anchor_result['coverage']:.3f}")
    else:
        print(anchor_result["message"])

    print(f"\nSummary written to: {out_path}")


if __name__ == "__main__":
    main()