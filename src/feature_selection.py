from sklearn.feature_selection import SelectKBest, chi2
import numpy as np

class FeatureSelector:
    def __init__(self, k=8):
        self.selector = SelectKBest(score_func=chi2, k=k)

    def fit_transform(self, X, y):
        # FIT pakai numpy → TIDAK SIMPAN NAMA KOLOM
        return self.selector.fit_transform(X.values, y)

    def transform(self, X):
        # TRANSFORM pakai numpy → AMAN
        return self.selector.transform(X.values)
