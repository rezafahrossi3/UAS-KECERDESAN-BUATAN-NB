import joblib
from src.preprocessing import Preprocessing
from src.feature_selection import FeatureSelector
from src.model import HeartDiseaseModel


class Trainer:
    def __init__(self, data_path, model_path):
        """
        data_path  : lokasi dataset CSV
        model_path : lokasi penyimpanan model
        """
        self.data_path = data_path
        self.model_path = model_path

        self.preprocessing = Preprocessing(self.data_path)
        self.feature_selector = FeatureSelector(k=8)
        self.model = HeartDiseaseModel()

    def train(self):
        """
        Proses training model
        """
        # 1. preprocessing & split data
        X_train, X_test, y_train, y_test = self.preprocessing.process()

        # 2. feature selection
        X_train_fs = self.feature_selector.fit_transform(X_train, y_train)

        # 3. training model Naive Bayes
        self.model.train(X_train_fs, y_train)

        # 4. simpan model + feature selector
        joblib.dump(
            {
                "model": self.model,
                "feature_selector": self.feature_selector
            },
            self.model_path
        )

        print("✅ Training selesai")
        print(f"✅ Model disimpan di: {self.model_path}")

        # return untuk evaluasi jika dibutuhkan
        return X_test, y_test
