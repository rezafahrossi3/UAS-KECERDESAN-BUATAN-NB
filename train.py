import os
import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.preprocessing import Preprocessing
from src.feature_selection import FeatureSelector
from src.model import HeartDiseaseModel


def main():
    print("🚀 Mulai training model Naive Bayes...\n")

    # ==============================
    # 1. Pastikan folder models ada
    # ==============================
    os.makedirs("models", exist_ok=True)

    # ==============================
    # 2. Preprocessing Data
    # ==============================
    prep = Preprocessing("data/raw/heart.csv")
    X_train, X_test, y_train, y_test = prep.process()

    print("📊 Data berhasil diproses")
    print(f"   Train size : {X_train.shape}")
    print(f"   Test size  : {X_test.shape}\n")

    # ==============================
    # 3. Feature Selection
    # ==============================
    fs = FeatureSelector(k=8)
    X_train_fs = fs.fit_transform(X_train, y_train)
    X_test_fs = fs.transform(X_test)

    print("🎯 Feature Selection selesai")
    print(f"   Jumlah fitur terpilih: {X_train_fs.shape[1]}\n")

    # ==============================
    # 4. Training Model
    # ==============================
    model = HeartDiseaseModel()
    model.train(X_train_fs, y_train)

    print("🧠 Model Naive Bayes berhasil dilatih\n")

    # ==============================
    # 5. Evaluasi Model (DATA TESTING)
    # ==============================
    y_pred = model.predict(X_test_fs)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    print("📈 Hasil Evaluasi Model")
    print(f"   Accuracy  : {accuracy:.4f}")
    print(f"   Precision : {precision:.4f}")
    print(f"   Recall    : {recall:.4f}")
    print(f"   F1-Score  : {f1:.4f}\n")

    print("📄 Classification Report:")
    print(classification_report(y_test, y_pred))

    print("📊 Confusion Matrix:")
    print(cm)
    print()

    # ==============================
    # 6. Simpan Model, Metrik, & CM
    # ==============================
    joblib.dump((model, fs), "models/naive_bayes.pkl")
    joblib.dump(metrics, "models/metrics.pkl")
    np.save("models/confusion_matrix.npy", cm)

    print("💾 Model disimpan di        : models/naive_bayes.pkl")
    print("💾 Metrik disimpan di       : models/metrics.pkl")
    print("💾 Confusion Matrix disimpan: models/confusion_matrix.npy")

    print("\n✅ Training & evaluasi selesai dengan sukses!")


if __name__ == "__main__":
    main()
