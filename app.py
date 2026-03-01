from flask import Flask, render_template, request
import joblib
import re
import nltk
from nltk.corpus import stopwords

app = Flask(__name__)

# Load full pipeline model
model = joblib.load("model.pkl")

nltk.download('stopwords')
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        news_text = request.form["news"]

        cleaned = clean_text(news_text)

        # VERY IMPORTANT: pass as list
        pred = model.predict([cleaned])[0]

        prediction = "REAL" if pred == 1 else "FAKE"

    return render_template(
        "index.html",
        prediction=prediction,
        confidence="--",
        accuracy="Linear SVM (Balanced)",
        history=[]
    )

if __name__ == "__main__":
    app.run(debug=True)