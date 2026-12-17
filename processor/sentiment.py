import joblib
import os
from django.conf import settings

MODEL_DIR = os.path.join(settings.BASE_DIR, 'processor', 'ml_models')

model = joblib.load(os.path.join(MODEL_DIR, 'sentiment_model.pkl'))

tfidf_vectorizer = joblib.load(
    os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')
)


def predict_sentiment(review):
    review_vector = tfidf_vectorizer.transform([review])
    prediction = model.predict(review_vector)[0]
    return prediction