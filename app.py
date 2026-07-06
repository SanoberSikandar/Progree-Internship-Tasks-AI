"""
Intelligent Multi-Class Natural Language Text Sentiment Classifier
Backend: Flask + Scikit-Learn + NLTK
"""

from flask import Flask, request, jsonify, render_template
import nltk
import re
import json
import pickle
import os
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score, classification_report, confusion_matrix, accuracy_score
)
from sklearn.pipeline import Pipeline

# ── Download NLTK resources ──────────────────────────────────────────────────
for pkg in ["stopwords", "wordnet", "omw-1.4", "punkt"]:
    nltk.download(pkg, quiet=True)

app = Flask(__name__)

# ── Training Data ─────────────────────────────────────────────────────────────
TRAINING_DATA = [
    # Positive
    ("I absolutely love this product! It's amazing and works perfectly.", "Positive"),
    ("This is the best purchase I have ever made. Highly recommend!", "Positive"),
    ("Fantastic quality and super fast delivery. Very happy customer.", "Positive"),
    ("The service was outstanding and the staff were incredibly helpful.", "Positive"),
    ("Wonderful experience from start to finish. Will definitely come back.", "Positive"),
    ("Really impressed with the quality. Exceeded my expectations completely.", "Positive"),
    ("Great product, great price, great service. What more could you ask for?", "Positive"),
    ("I'm so thrilled with this purchase! It works beautifully.", "Positive"),
    ("Excellent craftsmanship and attention to detail. Truly delightful.", "Positive"),
    ("Super happy with this! The quality is top notch and arrived quickly.", "Positive"),
    ("Everything about this was perfect. Loved every moment.", "Positive"),
    ("Absolutely brilliant! I would recommend this to everyone I know.", "Positive"),
    ("What a great find! Affordable and works exactly as described.", "Positive"),
    ("Five stars all the way! Couldn't be more satisfied.", "Positive"),
    ("The results are phenomenal. I feel so confident now.", "Positive"),
    ("I am happy, because i successfully completed my internship project.", "Positive"),

    # Negative
    ("This is terrible! Waste of money and complete garbage.", "Negative"),
    ("Awful experience. The product broke after one day. Very disappointed.", "Negative"),
    ("Horrible quality. Would not recommend this to anyone at all.", "Negative"),
    ("Complete waste of time and money. The worst product I've ever used.", "Negative"),
    ("Extremely dissatisfied. The service was rude and unhelpful.", "Negative"),
    ("This product is a scam. Nothing works as advertised. Total fraud.", "Negative"),
    ("I hate this so much. It's ugly, cheap, and falls apart instantly.", "Negative"),
    ("Terrible customer support. They ignored my complaints completely.", "Negative"),
    ("Do not buy this. It's broken right out of the box.", "Negative"),
    ("Very poor quality. Looks nothing like the pictures. Very misleading.", "Negative"),
    ("Such a disappointment. I expected so much more from this brand.", "Negative"),
    ("Broken on arrival. Returning immediately. Absolutely unacceptable.", "Negative"),
    ("The worst experience of my life. Stay far away from this brand.", "Negative"),
    ("I regret buying this. It stopped working after three uses.", "Negative"),
    ("Disgusting product. Smells awful and feels very cheap.", "Negative"),

    # Neutral
    ("The product is okay. It does what it says, nothing more.", "Neutral"),
    ("Average product. Neither good nor bad. Just mediocre overall.", "Neutral"),
    ("It's acceptable for the price. Not great, not terrible either.", "Neutral"),
    ("Standard quality. Meets basic expectations but doesn't stand out.", "Neutral"),
    ("The item arrived on time. Packaging was fine. Product is average.", "Neutral"),
    ("It's functional. Does the job but there's nothing special about it.", "Neutral"),
    ("Fairly ordinary product. Works as described, I suppose.", "Neutral"),
    ("The quality is decent. Nothing to get excited about though.", "Neutral"),
    ("It's a mixed bag. Some things I like, others not so much.", "Neutral"),
    ("Reasonable product at a reasonable price. Pretty standard stuff.", "Neutral"),
    ("Not bad but not great either. It's just fine for casual use.", "Neutral"),
    ("Average performance. I have seen better but also much worse.", "Neutral"),
    ("It does what it's supposed to do. No complaints, no praises.", "Neutral"),
    ("The product is satisfactory. Nothing special to mention.", "Neutral"),
    ("Moderate quality. I might try a different brand next time.", "Neutral"),

    # Angry
    ("I am absolutely furious! This is completely unacceptable behavior!", "Angry"),
    ("How dare they treat customers like this! Outrageous and infuriating!", "Angry"),
    ("I want to speak to the manager NOW. This is beyond ridiculous!", "Angry"),
    ("This makes my blood boil! I am so angry I can barely type.", "Angry"),
    ("Unbelievable incompetence! I have never been this livid in my life!", "Angry"),
    ("I'm seething with rage. They completely ruined my experience!", "Angry"),
    ("I am beyond furious at this point. This is inexcusable behavior.", "Angry"),
    ("Total disgrace! I am filing a formal complaint immediately!", "Angry"),
    ("Absolutely enraged. They wasted my time and money deliberately.", "Angry"),
    ("I cannot believe how badly they handled this. I am livid!", "Angry"),
    ("This is criminal! I demand a full refund and a formal apology!", "Angry"),
    ("Pure rage right now. I have never been treated so poorly.", "Angry"),
    ("I'm so angry I could scream! How is this company still operating?!", "Angry"),
    ("Fuming! This is the most disrespectful thing I have ever witnessed.", "Angry"),
    ("Complete and utter incompetence. I am absolutely outraged by this!", "Angry"),

    # Sad
    ("I'm heartbroken. This was a gift and it arrived completely damaged.", "Sad"),
    ("Feeling really disappointed and let down. I trusted this brand.", "Sad"),
    ("So sad about this experience. I had such high hopes for it.", "Sad"),
    ("This made me cry. I saved up for this and it's just broken.", "Sad"),
    ("I feel so let down and upset. Expected so much better from them.", "Sad"),
    ("It's deeply upsetting to see the quality has gone so downhill.", "Sad"),
    ("Heartbroken by this purchase. It was supposed to be special.", "Sad"),
    ("I feel genuinely sad about this. It means a lot to me and failed.", "Sad"),
    ("So much disappointment. I'm honestly quite devastated by this.", "Sad"),
    ("This broke my heart. I thought this would make someone happy.", "Sad"),
    ("Feeling really blue about this whole experience. Very unhappy.", "Sad"),
    ("I'm really down about this. It didn't work out as I had hoped.", "Sad"),
    ("So disheartened. I believed the reviews but they were all wrong.", "Sad"),
    ("Truly saddened by the outcome. I expected so much better.", "Sad"),
    ("This left me feeling hollow and deeply disappointed inside.", "Sad"),
]

MODEL_PATH = "model.pkl"
METRICS_PATH = "metrics.json"

# ── Text Preprocessor ─────────────────────────────────────────────────────────
class TextPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def clean(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"http\S+|www\S+", "", text)       # remove URLs
        text = re.sub(r"[^a-z\s]", " ", text)            # keep only letters
        text = re.sub(r"\s+", " ", text).strip()          # collapse spaces
        tokens = text.split()
        tokens = [t for t in tokens if t not in self.stop_words and len(t) > 1]
        tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        return " ".join(tokens)

preprocessor = TextPreprocessor()

def preprocess_batch(texts):
    return [preprocessor.clean(t) for t in texts]

# ── Model Training ────────────────────────────────────────────────────────────
def train_model():
    texts, labels = zip(*TRAINING_DATA)
    cleaned = preprocess_batch(texts)

    X_train, X_test, y_train, y_test = train_test_split(
        cleaned, labels, test_size=0.25, random_state=42, stratify=labels
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=8000,
            sublinear_tf=True,
            min_df=1
        )),
        ("clf", LogisticRegression(
            C=5.0,
            max_iter=1000,
            solver="lbfgs",
            random_state=42
        )),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    classes = sorted(set(labels))
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    report = classification_report(y_pred, y_test, labels=classes, output_dict=True, zero_division=0)

    metrics = {
        "accuracy":        round(accuracy_score(y_test, y_pred) * 100, 2),
        "f1_macro":        round(f1_score(y_test, y_pred, average="macro",    zero_division=0) * 100, 2),
        "f1_weighted":     round(f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2),
        "classes":         classes,
        "confusion_matrix": cm.tolist(),
        "class_report":    {
            cls: {
                "precision": round(report[cls]["precision"] * 100, 1),
                "recall":    round(report[cls]["recall"]    * 100, 1),
                "f1":        round(report[cls]["f1-score"]  * 100, 1),
                "support":   int(report[cls]["support"]),
            }
            for cls in classes if cls in report
        },
        "train_size": len(X_train),
        "test_size":  len(X_test),
    }

    with open(MODEL_PATH,   "wb") as f: pickle.dump(pipeline,  f)
    with open(METRICS_PATH, "w")  as f: json.dump(metrics, f)

    print(f"✅ Model trained — Accuracy: {metrics['accuracy']}%  F1(macro): {metrics['f1_macro']}%")
    return pipeline, metrics

# ── Load or train ─────────────────────────────────────────────────────────────
if os.path.exists(MODEL_PATH) and os.path.exists(METRICS_PATH):
    with open(MODEL_PATH,   "rb") as f: model   = pickle.load(f)
    with open(METRICS_PATH, "r")  as f: metrics = json.load(f)
    print("✅ Loaded saved model.")
else:
    model, metrics = train_model()

# ── Sentiment emoji & colour map ──────────────────────────────────────────────
SENTIMENT_META = {
    "Positive": {"emoji": "😊", "color": "#22c55e"},
    "Negative": {"emoji": "😞", "color": "#ef4444"},
    "Neutral":  {"emoji": "😐", "color": "#94a3b8"},
    "Angry":    {"emoji": "😡", "color": "#f97316"},
    "Sad":      {"emoji": "😢", "color": "#3b82f6"},
}

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/classify", methods=["POST"])
def classify():
    data = request.get_json()
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400

    cleaned   = preprocessor.clean(text)
    sentiment = model.predict([cleaned])[0]
    proba     = model.predict_proba([cleaned])[0]
    classes   = model.classes_.tolist()

    probabilities = [
        {
            "label":       cls,
            "probability": round(float(prob) * 100, 1),
            "emoji":       SENTIMENT_META.get(cls, {}).get("emoji", "❓"),
            "color":       SENTIMENT_META.get(cls, {}).get("color", "#999"),
        }
        for cls, prob in sorted(zip(classes, proba), key=lambda x: -x[1])
    ]

    return jsonify({
        "original_text":  text,
        "cleaned_text":   cleaned,
        "sentiment":      sentiment,
        "confidence":     round(float(max(proba)) * 100, 1),
        "emoji":          SENTIMENT_META.get(sentiment, {}).get("emoji", "❓"),
        "color":          SENTIMENT_META.get(sentiment, {}).get("color", "#999"),
        "probabilities":  probabilities,
    })

@app.route("/api/metrics")
def get_metrics():
    return jsonify(metrics)

@app.route("/api/retrain", methods=["POST"])
def retrain():
    global model, metrics
    if os.path.exists(MODEL_PATH):  os.remove(MODEL_PATH)
    if os.path.exists(METRICS_PATH): os.remove(METRICS_PATH)
    model, metrics = train_model()
    return jsonify({"status": "ok", "metrics": metrics})

@app.route("/api/preprocess", methods=["POST"])
def preprocess_preview():
    data = request.get_json()
    text = data.get("text", "")
    return jsonify({
        "original": text,
        "cleaned":  preprocessor.clean(text),
        "steps": {
            "lowercased":       text.lower(),
            "urls_removed":     re.sub(r"http\S+|www\S+", "", text.lower()),
            "special_removed":  re.sub(r"[^a-z\s]", " ", re.sub(r"http\S+|www\S+", "", text.lower())),
            "final_cleaned":    preprocessor.clean(text),
        }
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
