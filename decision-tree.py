import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, classification_report
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

df = load_iris()

X, y = df.data, df.target




X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)



model = DecisionTreeClassifier(
    max_depth=3,
    min_samples_leaf =5,
    criterion="gini",
    random_state = 42
    )

model.fit(X_train, y_train)


feature_names = df.feature_names
print(feature_names)
rules = export_text(model, feature_names= list(feature_names))
print(rules)

importances = pd.DataFrame({
    "feature" : feature_names,
    "importance" : model.feature_importances_
}).sort_values("importance", ascending = False)

print("\nFeature importance: ")
print(importances)

print(f"Accuracy score: {model.score(X_test, y_test):.4f}")

