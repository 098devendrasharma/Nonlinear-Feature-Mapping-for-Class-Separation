import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

# Generate synthetic dataset
X, y = make_classification(
    n_samples=1000,        # total samples
    n_features=5,          # number of features
    n_informative=2,       # useful features
    n_redundant=1,         # correlated features
    n_clusters_per_class=1,
    class_sep=0.8,         
    flip_y=0.05,           
    random_state=42
)

# Convert to DataFrame
columns = [f"feature{i}" for i in range(1, 6)]
df = pd.DataFrame(X, columns=columns)
df["label"] = y

# Save dataset
df.to_csv("data/train.csv", index=False)

print("Dataset generated and saved to data/train.csv")
print(df.head())
