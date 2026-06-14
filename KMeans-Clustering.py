from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import numpy as np
import pandas as pd

data = pd.DataFrame({
    "monthly_spend" : np.concatenate([
        np.random.normal(200, 50, 200),
        np.random.normal(800, 100, 200),
        np.random.normal(2500, 300, 100)
    ]),
    "sessions_per_month" : np.concatenate([
        np.random.normal(5,2, 200),
        np.random.normal(20, 5, 200),
        np.random.normal(60, 10, 100)
    ]),
    "avg_order_value" : np.concatenate([
        np.random.normal(30, 10, 200), 
        np.random.normal(80, 20, 200),
        np.random.normal(300, 50, 100)
    ])
})

scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

inertias = []

k_range = range(2, 10)
for k in k_range:
  km = KMeans(n_clusters = k, random_state = 42, n_init = 10)
  km.fit(X_scaled)
  inertias.append(km.inertia_)

  kmeans = KMeans(n_clusters = 3, random_state = 42, n_init =10)
  data["cluster"] = kmeans.fit_predict(X_scaled)


  profile = data.groupby("cluster").agg({
      "monthly_spend" : "mean", 
      "sessions_per_month" : "mean",
      "avg_order_value" : "mean",
      "cluster" : "count"
  }).rename(columns={"cluster": "user_count"})


  print(" cluster segementing: ")
  print(profile.round(1))

