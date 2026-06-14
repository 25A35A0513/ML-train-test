import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge

np.random.seed(42)
X = np.sort(np.random.uniform( 0, 2*np.pi, 30)).reshape(-1, 1)
y = np.sin(X.ravel()) + np.random.normal(0, 0.3, 30)

underfit = Pipeline([
    ("poly" : PolynomialFeatures(degree = 1)),
    ("reg" : LinearRegression())
])

goodffit = Pipeline([
    ("poly" : PolynomialFeatures(degree = 4)),
    ("reg" : LinearRegression())
])

overfit = Pipeline([
    ("poly" : PolynomialFeatures(degree = 15)),
    ("reg" : LinearRegression())
])

def evaluate_model(model, X, y):
  from sklearn.model_selection import cross_val_score
  test_score = cross_val_score(model, X, y, cv=5, scoring = "r2")
  return test_score.mean()

# Real demonstration of the bias-variance tradeoff
models = {
    "Underfit (degree=1)": Pipeline([("p", PolynomialFeatures(1)), ("r", Ridge())]),
    "Good fit (degree=4)": Pipeline([("p", PolynomialFeatures(4)), ("r", Ridge())]),
    "Overfit (degree=15)": Pipeline([("p", PolynomialFeatures(15)), ("r", LinearRegression())]),
}

for name, model in models.items():
    from sklearn.model_selection import train_test_split
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
    model.fit(X_tr, y_tr)
    train_r2 = model.score(X_tr, y_tr)
    test_r2  = model.score(X_te, y_te)
    gap = train_r2 - test_r2
    problem = "UNDERFITTING" if train_r2 < 0.6 else ("OVERFITTING" if gap > 0.2 else "GOOD")
    print(f"{name}:")
    print(f"  Train R²: {train_r2:.3f}  |  Test R²: {test_r2:.3f}  |  Gap: {gap:.3f}  → {problem}\n")

