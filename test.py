import joblib
import pandas as pd

model, fs = joblib.load("models/naive_bayes.pkl")

sample = pd.DataFrame([{
    "age": 55,
    "sex": 1,
    "cp": 2,
    "trestbps": 140,
    "chol": 240,
    "fbs": 0,
    "restecg": 1,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 1.2,
    "slope": 2,
    "ca": 0,
    "thal": 2
}])

sample_fs = fs.transform(sample)
pred = model.predict(sample_fs)

print("Hasil Prediksi:")
print("❤️ Penyakit Jantung" if pred[0] == 1 else "✅ Sehat")
