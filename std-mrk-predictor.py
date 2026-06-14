import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression

import matplotlib.pyplot as plt

print(np.random.seed(42))
n = 300

study_hours = np.random.uniform(1, 12, n)
sleep_hours = np.random.uniform(4, 9, n)        #Defineing student data
attendence = np.random.uniform(50, 100, n)


#data classification

score = (
    5.2 * study_hours +
    2.1 * sleep_hours +
    0.3 * attendence +
    np.random.normal(0, 5, n)
).clip(0, 100)

#data framing --- converting data into tabular format with labels
df = pd.DataFrame({
    "study_hours" : study_hours,
    "sleep_hours" : sleep_hours,
    "attendence_pct" : attendence,
    "final_score" : score
    })

#cleaning data
X = df[["study_hours", "sleep_hours", "attendence_pct"]]
y = df["final_score"]


#spliting
X_train, X_test, y_train, y_test = train_test_split(X, y,test_size = 0.2, random_state=42)



#model building

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

#training

model = LinearRegression()
model.fit(X_train_sc, y_train)

#evaluate

y_predict = model.predict(X_test_sc)


#regression analysis
mse = mean_squared_error(y_test, y_predict)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_predict)

print("mse:", mse, "\nrmse:", rmse, "\nr2_score", r2)


#interpretation

feature_names = X.columns

coef_df = pd.DataFrame({
    "features" : feature_names,
    "coefficient" : model.coef_,
    "abs_importance" : np.abs(model.coef_)
    }).sort_values("abs_importance", ascending=False)

print("\nWhate model learned")
print(coef_df.to_string(index= False))


new_std = pd.DataFrame({
    "study_hours": [8],
    "sleep_hours" : [7],
    "attendence_pct" : [85]
    })

new_std_sc = scaler.transform(new_std)
pred = model.predict(new_std_sc)[0]
print(f"\nNew student prediction with 8, 7, 85: {pred:.4f}/100")

