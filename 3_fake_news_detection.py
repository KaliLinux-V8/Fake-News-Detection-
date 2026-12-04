"""
Fake News Detection
Dataset: ISOT -> Fake.csv and True.csv (columns title, text, subject, date)
Run:  python 3_fake_news_detection.py --fake Fake.csv --true True.csv
"""
import argparse, re
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, ConfusionMatrixDisplay


def clean(text: str) -> str:
    text = str(text)
    # ---- remove leakage: ISOT real articles start with "CITY (Reuters) -" ----
    text = re.sub(r"^.{0,60}\(reuters\)\s*-?\s*", " ", text, flags=re.I)
    text = re.sub(r"\breuters\b|\bimage via\b|\bfeatured image\b", " ", text, flags=re.I)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^A-Za-z\s']", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def main(fake_path, true_path):
    fake = pd.read_csv(fake_path).assign(label=1)   # 1 = fake
    true = pd.read_csv(true_path).assign(label=0)   # 0 = real
    df = pd.concat([fake, true], ignore_index=True).drop_duplicates(subset="text")
    df["content"] = (df["title"].fillna("") + " " + df["text"].fillna("")).map(clean)
    df = df[df["content"].str.len() > 20]

    X_train, X_test, y_train, y_test = train_test_split(
        df["content"], df["label"], test_size=0.2, stratify=df["label"], random_state=42)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "PassiveAggressive": PassiveAggressiveClassifier(max_iter=1000, random_state=42),
    }
    best_pipe, best_acc, best_name = None, 0, ""
    for name, clf in models.items():
        pipe = Pipeline([("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                                   max_df=0.7, min_df=5, sublinear_tf=True)),
                         ("clf", clf)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        acc = (pred == y_test).mean()
        print(f"\n=== {name} | accuracy={acc:.4f} ===")
        print(classification_report(y_test, pred, target_names=["real", "fake"], digits=4))
        if acc > best_acc:
            best_pipe, best_acc, best_name = pipe, acc, name

    ConfusionMatrixDisplay.from_estimator(best_pipe, X_test, y_test,
                                          display_labels=["real", "fake"], cmap="Blues")
    plt.title(f"Confusion matrix - {best_name}")
    plt.savefig("fakenews_confusion_matrix.png", dpi=150, bbox_inches="tight")

    # Words most associated with each class
    words = best_pipe.named_steps["tfidf"].get_feature_names_out()
    coefs = best_pipe.named_steps["clf"].coef_[0]
    order = coefs.argsort()
    print("\nTop REAL indicators:", [words[i] for i in order[:20]])
    print("Top FAKE indicators:", [words[i] for i in order[-20:]])

    joblib.dump(best_pipe, "fakenews_model.joblib")
    print("Saved fakenews_model.joblib")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", required=True)
    ap.add_argument("--true", required=True)
    a = ap.parse_args()
    main(a.fake, a.true)
