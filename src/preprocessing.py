import pandas as pd
from sklearn.model_selection import train_test_split

class Preprocessing:
    def __init__(self, path):
        self.path = path

    def process(self):
        df = pd.read_csv(self.path)

        # hapus data kosong
        df.dropna(inplace=True)

        X = df.drop('target', axis=1)
        y = df['target']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        return X_train, X_test, y_train, y_test
