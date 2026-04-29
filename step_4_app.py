from flask import Flask, render_template, request
import joblib
from step_5_evidence_search import search_web_evidence

app = Flask(__name__)

model = joblib.load("models/fake_news_model.pkl")

def predict_statement(statement):
    statement = statement.lower().strip()
    proba = model.predict_proba([statement])[0]
    prediction = model.predict([statement])[0]
    confidence = max(proba)
    return prediction, confidence

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    confidence = None
    display_result = None
    statement = ""
    evidence = []

    if request.method == "POST":
        statement = request.form.get("statement", "")
        if statement.strip():
            prediction, confidence = predict_statement(statement)
            display_result = "Likely Real" if prediction == "real" else "Likely Fake"
            query = f"{statement} fact check"
            evidence = search_web_evidence(query, max_results=5)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        display_result=display_result,
        statement=statement,
        evidence=evidence
    )

if __name__ == "__main__":
    app.run(debug=True)