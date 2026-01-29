
import numpy as np
import pandas as pd

def generate_synthetic_data(n=1000, seed=42):
    np.random.seed(seed)

    income = np.random.normal(50000, 15000, n)
    debt_ratio = np.clip(np.random.normal(0.3, 0.1, n), 0, 1)

    # simple risk logic
    risk_score = 0.6 * debt_ratio + 0.00001 * income
    default = (risk_score > np.percentile(risk_score, 70)).astype(int)

    return pd.DataFrame({
        "income": income,
        "debt_ratio": debt_ratio,
        "default": default
    })
