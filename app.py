#first commmit - praanesh
import nltk
import pandas as pd
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from langdetect import detect
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import streamlit as st

nltk.download('punkt')
nltk.download('stopwords')

# Load dataset
df = pd.read_csv("nlpdts1.csv")   # keep CSV in same folder

def preprocess_text(text):
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word.isalnum()]

    try:
        if detect(text) != 'en':
            return ""
    except:
        return ""

    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word.lower() for word in tokens if word.lower() not in stop_words]

    stemmer = PorterStemmer()
    stemmed_tokens = [stemmer.stem(word) for word in filtered_tokens]

    return " ".join(stemmed_tokens)

# Prepare data
X = df['review']
y = df['sentiment'].map({'positive': 1, 'negative': 0})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Pipeline([
    ('vectorizer', TfidfVectorizer()),
    ('classifier', MultinomialNB())
])

model.fit(X_train, y_train)

# ---------- Streamlit UI ----------
st.title("🧠 Sentiment Analysis Web App")
st.write("Enter a review to predict sentiment")

user_review = st.text_area("Enter your review")

if st.button("Analyze Sentiment"):
    prediction = model.predict([user_review])
    sentiment = "Positive 😊" if prediction[0] == 1 else "Negative 😞"
    st.success(f"Sentiment: {sentiment}")       