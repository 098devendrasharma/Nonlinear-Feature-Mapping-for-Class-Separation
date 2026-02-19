from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
import joblib
from preprocessing import load_data

X_train, X_test, y_train, y_test = load_data("data/train.csv")

param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': [0.01, 0.1, 1, 'scale'],
}


grid = GridSearchCV(SVC(kernel='rbf'), param_grid, cv=5)
grid.fit(X_train, y_train)

print("Best params:", grid.best_params_)

# Save best model
joblib.dump(grid.best_estimator_, "models/svm_rbf.pkl")
