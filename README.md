# SentimentIQ — Multi-Class NLP Text Sentiment Classifier

A full-stack NLP web app that classifies text into 5 sentiment categories:
**Positive**, **Negative**, **Neutral**, **Angry**, **Sad**

---

## 📁 Project Structure

```
sentiment_classifier/
├── app.py              ← Flask backend + ML model
├── requirements.txt    ← Python dependencies
├── templates/
│   └── index.html      ← Frontend web UI
└── README.md
```

---

## ⚙️ Setup & Run

### Step 1 — Open terminal in this folder
```bash
cd sentiment_classifier
```

### Step 2 — (Optional) Create a virtual environment
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Run the app
```bash
python app.py
```

### Step 5 — Open browser
Go to: **http://localhost:5000**

---

## 🧠 How It Works

| Step | What happens |
|------|-------------|
| 1 | Text is **lowercased** and URLs are stripped |
| 2 | **Special characters** removed |
| 3 | **Stop-words** removed using NLTK English corpus |
| 4 | **Lemmatization** using WordNet Lemmatizer |
| 5 | Cleaned text → **TF-IDF vectorizer** (1–2 ngrams, 8000 features) |
| 6 | **Logistic Regression** (multinomial) predicts class + probabilities |

---

## 📊 Features

- **Classify tab** — Type text, see sentiment + confidence + all class probabilities
- **Metrics tab** — Accuracy, F1-macro, F1-weighted, per-class report, confusion matrix
- **Preprocess tab** — See each preprocessing step applied to your text
- **Retrain button** — Retrain from scratch and refresh metrics

---

## 🏷️ Classes

| Class | Description |
|-------|-------------|
| 😊 Positive | Happy, satisfied, praising |
| 😞 Negative | Dissatisfied, critical, disappointed |
| 😐 Neutral  | Indifferent, objective, average |
| 😡 Angry    | Furious, outraged, livid |
| 😢 Sad      | Heartbroken, upset, let down |

---

## 🛠️ Tech Stack

- **Python 3.8+**
- **Flask** — web server
- **Scikit-Learn** — TF-IDF + Logistic Regression pipeline
- **NLTK** — stop-word removal & WordNet lemmatization
- **Vanilla JS + CSS** — no frontend framework needed
