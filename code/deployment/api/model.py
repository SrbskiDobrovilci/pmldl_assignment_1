import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
import os

# Simple sentiment analysis model for demonstration
class SentimentModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=1000)
        self.model = LogisticRegression()
        
        # Train on some sample data (in real scenario, this would be pre-trained)
        self._train_sample_model()
    
    def _train_sample_model(self):
        # Sample training data
        texts = [
            "I love this movie", "Great film", "Excellent acting",
            "Terrible movie", "Awful experience", "Very bad",
            "Amazing story", "Wonderful direction", "Poor acting",
            "Not good", "Very good", "Extremely disappointing"
        ]
        labels = [1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0]  # 1: positive, 0: negative
        
        # Train vectorizer and model
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)
    
    def predict(self, text):
        X = self.vectorizer.transform([text])
        prediction = self.model.predict(X)[0]
        confidence = np.max(self.model.predict_proba(X))
        return prediction, confidence

# Global model instance
model = SentimentModel()

def predict_sentiment(text):
    """Predict sentiment for given text"""
    return model.predict(text)

# Save the model (optional)
def save_model():
    os.makedirs("../../models", exist_ok=True)
    joblib.dump(model, "../../models/sentiment_model.pkl")

if __name__ == "__main__":
    save_model()