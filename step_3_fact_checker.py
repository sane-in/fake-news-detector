import joblib

model = joblib.load("models/fake_news_model.pkl")

def predict_statement(statement):
    statement = statement.lower().strip()
    proba = model.predict_proba([statement])[0]
    classes = model.classes_
    prediction = model.predict([statement])[0]
    confidence = max(proba)
    return prediction, confidence, classes, proba

if __name__ == "__main__":
    print("Fake News Detector is ready.")
    user_text = input("Enter a statement to check: ")
    prediction, confidence, classes, proba = predict_statement(user_text)
    print("Prediction:", prediction)
    print("Confidence:", round(confidence * 100, 2), "%")