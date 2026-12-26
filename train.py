"""Pelatihan dan evaluasi: python train.py (tambahkan --compare untuk membandingkan model)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import (GroupKFold, KFold, cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

TARGET = "CompressiveStrength"


def load_data():
    return pd.read_csv(Path(__file__).parent / "concrete.csv").drop_duplicates(ignore_index=True)


def final_model():
    return XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.05,
                        subsample=0.8, random_state=42)


def split(df):
    X, y = df.drop(columns=TARGET), df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def scores(y, pred):
    return {"MAE": mean_absolute_error(y, pred), "RMSE": root_mean_squared_error(y, pred),
            "R2": r2_score(y, pred)}


def evaluate(df):
    Xtr, Xte, ytr, yte = split(df)
    model = final_model().fit(Xtr, ytr)
    pred = model.predict(Xte)
    cv_pred = cross_val_predict(final_model(), Xtr, ytr, cv=KFold(5, shuffle=True, random_state=0))
    imp = permutation_importance(model, Xte, yte, n_repeats=10, random_state=42,
                                 scoring="neg_mean_absolute_error")
    return {"model": model, "actual": yte, "pred": pred, "scores": scores(yte, pred),
            "linear": scores(yte, LinearRegression().fit(Xtr, ytr).predict(Xte)),
            # 90% kesalahan validasi silang berada di bawah nilai ini
            "margin": float(np.quantile(np.abs(ytr - cv_pred), 0.9)),
            "importance": pd.Series(imp.importances_mean, index=Xtr.columns).sort_values()}


def compare(df):
    Xtr, _, ytr, _ = split(df)
    X, y = df.drop(columns=TARGET), df[TARGET]
    # Baris dengan komposisi sama (umur boleh beda) masuk kelompok yang sama
    groups = df.groupby(list(X.columns.drop("Age"))).ngroup()
    models = {
        "Linear Regression": LinearRegression(),
        "SVR": make_pipeline(StandardScaler(), SVR(C=100, gamma=0.1)),
        "Neural network (64, 32)": make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64, 32), max_iter=3000, random_state=42)),
        "Random Forest": RandomForestRegressor(300, random_state=42),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=500, max_depth=4, learning_rate=0.05, random_state=42),
        "XGBoost": final_model(),
    }
    rows = []
    kinds = ["neg_mean_absolute_error", "r2"]
    for name, m in models.items():
        a = cross_validate(m, Xtr, ytr, cv=KFold(5, shuffle=True, random_state=0), scoring=kinds)
        b = cross_validate(m, X, y, cv=GroupKFold(5), groups=groups, scoring=kinds)
        rows.append([name, -a["test_neg_mean_absolute_error"].mean(), a["test_r2"].mean(),
                     -b["test_neg_mean_absolute_error"].mean(), b["test_r2"].mean()])
    return pd.DataFrame(rows, columns=["Model", "MAE", "R2", "MAE_campuran_baru", "R2_campuran_baru"])


if __name__ == "__main__":
    data = load_data()
    result = evaluate(data)
    print("Baris:", len(data))
    print("XGBoost:", result["scores"], "\nLinear:", result["linear"])
    print("Rentang 90%:", result["margin"])
    print(result["importance"].iloc[::-1])
    if "--compare" in sys.argv:
        table = compare(data)
        table.to_csv("comparison.csv", index=False)
        print(table.round(3).to_string(index=False))
