from sklearn.naive_bayes import GaussianNB

class HeartDiseaseModel:
    def __init__(self):
        self.model = GaussianNB()

    def train(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        """
        Mengembalikan probabilitas prediksi
        """
        return self.model.predict_proba(X)
