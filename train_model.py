import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load Gradient Data
print("Loading Continuous Dataset...")
df = pd.read_csv('crowd_risk_robust.csv')

X = df[['density', 'velocity_avg', 'turbulence', 'pressure']]
y = df['risk_score'] # Target is continuous (0.0 to 1.0)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Train XGBoost REGRESSOR (Not Classifier)
print("Training XGBoost Regressor...")
model_xgb = xgb.XGBRegressor(objective='reg:squarederror')
model_xgb.fit(X_train, y_train)

# 3. Train LightGBM REGRESSOR
print("Training LightGBM Regressor...")
model_lgb = lgb.LGBMRegressor(verbose=-1)
model_lgb.fit(X_train, y_train)

# 4. Evaluate (R2 Score implies how well it fits the curve)
score_xgb = model_xgb.score(X_test, y_test)
print(f"XGBoost R2 Score: {score_xgb:.4f} (1.0 is perfect)")

# 5. Save
model_xgb.save_model("model_xgb_reg.json")
model_lgb.booster_.save_model("model_lgb_reg.txt")
print("✅ Regression Models Saved.")