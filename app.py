from fastapi import FastAPI
from pydantic import BaseModel
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = FastAPI()

# Load the saved model
model = tf.keras.models.load_model("fake_news_cnn.h5")

# Load the saved tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

max_len = 32   # same as training

class NewsInput(BaseModel):
    text: str

@app.get("/")
def home():
    return {"status": "Fake News Detection API is running!"}

@app.post("/predict")
def predict_news(data: NewsInput):
    seq = tokenizer.texts_to_sequences([data.text])
    padded = pad_sequences(seq, maxlen=max_len)
    pred = model.predict(padded)[0][0]

    if pred > 0.5:
        return {"prediction": "REAL", "confidence": float(pred)}
    else:
        return {"prediction": "FAKE", "confidence": float(1 - pred)}
