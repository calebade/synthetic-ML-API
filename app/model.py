
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib
from synth_data import generate_synthetic_data

df = generate_synthetic_data()

X = df[["income", "debt_ratio"]]
y = df["default"]

model = LogisticRegression()
model.fit(X, y)

joblib.dump(model, "model.joblib")
