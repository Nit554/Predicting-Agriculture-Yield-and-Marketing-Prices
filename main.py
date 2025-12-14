import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from category_encoders import TargetEncoder
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression

# =======================
# Load and Prepare Dataset
# =======================
df = pd.read_csv("crops.csv")

features = [
    "Temperature_C", "Humidity_%", "pH", "Rainfall_mm",
    "Wind_Speed_m_s", "Solar_Radiation_MJ_m2_day",
    "State Name", "Dist Name", "Crop", "Year"
]
X = df[features].copy()
y = df["Yield_kg_per_ha"]

# Feature Engineering
X["Temp_Humidity"] = X["Temperature_C"] * X["Humidity_%"]
X["Rainfall_Solar"] = X["Rainfall_mm"] * X["Solar_Radiation_MJ_m2_day"]
X["Rainfall_sq"] = X["Rainfall_mm"] ** 2
X["Humidity_sq"] = X["Humidity_%"] ** 2

# Statistical Encoding
state_means = df.groupby("State Name")["Yield_kg_per_ha"].mean().to_dict()
dist_means = df.groupby("Dist Name")["Yield_kg_per_ha"].mean().to_dict()
X["State_Mean_Yield"] = X["State Name"].map(state_means)
X["Dist_Mean_Yield"] = X["Dist Name"].map(dist_means)

# Target Encoding for categorical features
encoder = TargetEncoder(cols=["State Name", "Dist Name", "Crop"])
X = encoder.fit_transform(X, y)

# =======================
# Split Dataset
# =======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

# =======================
# Model Definitions
# =======================
rf = RandomForestRegressor(
    n_estimators=200, max_depth=20, min_samples_split=5,
    n_jobs=1, random_state=42
)
xgb = XGBRegressor(
    n_estimators=500, max_depth=10, learning_rate=0.05,
    subsample=0.9, n_jobs=1, random_state=42
)
lgbm = LGBMRegressor(
    n_estimators=500, max_depth=10, learning_rate=0.05,
    subsample=0.9, n_jobs=1, random_state=42
)

stack_model = StackingRegressor(
    estimators=[('rf', rf), ('xgb', xgb), ('lgbm', lgbm)],
    final_estimator=LGBMRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        n_jobs=1, random_state=42
    ),
    n_jobs=1
)

# =======================
# Train and Evaluate
# =======================
stack_model.fit(X_train, y_train_log)
y_pred_log = stack_model.predict(X_test)
y_pred = np.expm1(y_pred_log)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print("=== Yield Model Performance ===")
print(f"R2 Score: {r2:.3f}")
print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")

# =======================
# MSP Prediction Section
# =======================
msp_data = {
    "Year": [1966, 1970, 1975, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2017],
    "Maize": [70, 75, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170],
    "Chickpea": [80, 85, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180],
    "Rice": [80, 85, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180],
    "Cotton": [110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210, 220]
}
msp_df = pd.DataFrame(msp_data)

X_msp = msp_df[["Year"]]
y_msp = msp_df["Rice"]

msp_model = LinearRegression()
msp_model.fit(X_msp, y_msp)

future_years = pd.DataFrame({"Year": [2020, 2025, 2030]})
predicted_msp = msp_model.predict(future_years)

print("\n=== MSP Predictions (Rice) ===")
for yr, price in zip(future_years["Year"], predicted_msp):
    print(f"Year {yr}: ₹{price:.2f} per quintal")

avg_yield = np.mean(y_pred)
msp_example = predicted_msp[0]
revenue = (avg_yield / 100) * msp_example

print(f"\nExample Revenue per hectare in 2020 (Rice): ₹{revenue:.2f}")

# =======================
# Figures and Visualizations
# =======================
models = {
    "Random Forest": stack_model.named_estimators_['rf'],
    "XGBoost": stack_model.named_estimators_['xgb'],
    "LightGBM": stack_model.named_estimators_['lgbm']
}

# --- Individual Model Feature Importances (Figs. 2–4)
for name, model in models.items():
    plt.figure(figsize=(9, 6))
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    plt.barh(range(len(importances)), importances[indices], align='center')
    plt.yticks(range(len(importances)), [X.columns[i] for i in indices])
    plt.gca().invert_yaxis()
    plt.xlabel('Feature Importance')
    plt.title(f'{name} Feature Importance')
    plt.tight_layout()
    plt.savefig(f"{name}_feature_importance.png", dpi=300)
    plt.close()

# --- Actual vs Predicted (Fig. 5)
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred, alpha=0.5, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Yield (kg/ha)')
plt.ylabel('Predicted Yield (kg/ha)')
plt.title('Actual vs Predicted Crop Yield (Stacked Model)')
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=300)
plt.close()

# --- MSP Trend (Fig. 6)
plt.figure(figsize=(7,5))
plt.plot(future_years["Year"], predicted_msp, marker='o', linestyle='-', color='green')
plt.xlabel('Year')
plt.ylabel('Predicted MSP (₹ per quintal)')
plt.title('Projected MSP Trend for Rice')
plt.grid(True)
plt.tight_layout()
plt.savefig("msp_trend_projection.png", dpi=300)
plt.close()

# --- Combined Feature Importance Comparison (Fig. 7)
fi_df = pd.DataFrame({
    'Feature': X.columns,
    'RF': models['Random Forest'].feature_importances_,
    'XGB': models['XGBoost'].feature_importances_,
    'LGBM': models['LightGBM'].feature_importances_
})

fi_df["Mean"] = fi_df[["RF", "XGB", "LGBM"]].mean(axis=1)
top_features = fi_df.sort_values("Mean", ascending=False).head(10)["Feature"]
fi_df_top = fi_df[fi_df["Feature"].isin(top_features)]

fi_df_top.plot(
    x='Feature',
    kind='barh',
    figsize=(10,6),
    title='Comparison of Top 10 Feature Importances Across Models'
)
plt.gca().invert_yaxis()
plt.xlabel('Relative Importance')
plt.tight_layout()
plt.savefig("combined_feature_importance.png", dpi=300)
plt.close()
