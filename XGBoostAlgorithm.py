import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris

iris = load_iris()

X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

xgb = XGBClassifier(
    n_estimators = 100,
    learning_rate = 0.1,
    max_depth = 4,
    subsample = 0.8,
    colsample_bytree = 0.8,
    reg_alpha = 0.1,
    reg_lambda = 1.0,
    eval_metric = "logloss",
    use_label_encoder = False,
    random_state = 42
    )

X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size = 0.15, random_state = 42)

xgb.fit(X_tr, y_tr, eval_set= [(X_val, y_val)], verbose = 50)

print(f"\nAccuracy score: {xgb.score(X_test, y_test):.4f}")
    






