from sklearn.metrics import accuracy_score, classification_report

class Evaluator:
    def evaluate(self, model, X_test, y_test):
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        print("Akurasi:", acc)
        print(classification_report(y_test, y_pred))
