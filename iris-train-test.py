import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

dt = pd.read_csv("Iris.csv")        #collecting dataset---------------------


if "Id" in dt.columns:
    dt.drop("Id", axis=1, inplace=True)


print(dt.info()) #dtyps, nulls
print(dt.describe()) #stats
print(dt.head())


#cleaning of datasets--------------------


#hadling missing values
dt.dropna(inplace=True)
X = dt.drop("Species", axis=1)#features
y = dt["Species"]


#model building---------

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size= 0.2, random_state = 42, stratify = y)

#stratify ensures the class balance is preserved in both sets
#random_status=42 keeps reproducibility - same split every run

print("\n Training Samples: ", len(X_train))
print("\n Testing Samples: ", len(X_test))


scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)  #fit + transform
X_test_scaled = scaler.transform(X_test)        #transform only


#training model------------------------

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

#6.. evaluate

y_pred = model.predict(X_test_scaled)

print(f"Accuracy:{accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))





#------ testing with dynamic values---------------



new_flower = [[5.1, 3.5, 1.4, 0.2]]

# Scale the new input
new_flower_scaled = scaler.transform(new_flower)

# Predict
prediction = model.predict(new_flower_scaled)

print("\nPredicted Species:", prediction[0])







