import os
import pandas as pd
from sklearn.datasets import fetch_california_housing

data = fetch_california_housing(as_frame=True)
df = data.frame
os.makedirs("data", exist_ok=True)
df.to_csv("data/california_housing_raw.csv", index=False)