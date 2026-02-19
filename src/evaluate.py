import joblib
from preprocessing import load_data
from sklearn.metrics import classification_report,accuracy_score

X_train, X_test, y_train, y_test = load_data("data/train.csv")

model = joblib.load("models/svm_rbf.pkl")

y_pred = model.predict(X_test)

print(accuracy_score(y_test,y_pred))
print(classification_report(y_test, y_pred))
