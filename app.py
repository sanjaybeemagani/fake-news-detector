import streamlit as st
import pandas as pd
import string
import joblib
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')


models = {
    "Naive Bayes": joblib.load("naive_bayes_model.pkl"),
    "SVM": joblib.load("svm_model.pkl"),
    "Logistic Regression": joblib.load("logistic_model.pkl")
}
vectorizer = joblib.load("vectorizer.pkl")

#
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    stop_words = set(stopwords.words("english"))
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)


st.title("📰 Fake News Detection App")
st.write("Paste a news article or headline to check if it's real or fake.")

text_input = st.text_area("Enter News Text")
model_choice = st.selectbox("Choose a Model", list(models.keys()))

if st.button("Detect"):
    if text_input.strip() == "":
        st.warning("Please enter news text.")
    else:
        cleaned_text = preprocess(text_input)
        features = vectorizer.transform([cleaned_text])
        model = models[model_choice]
        pred = model.predict(features)[0]
        prob = model.predict_proba(features)[0][pred]
        label = "🟢 Real" if pred == 0 else "🔴 Fake"
        st.markdown(f"### Prediction: {label}")
        st.markdown(f"**Confidence:** {prob:.2%}")
