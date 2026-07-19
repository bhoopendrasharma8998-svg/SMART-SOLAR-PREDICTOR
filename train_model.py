import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import joblib

print("Generating dataset and training ML model...")

np.random.seed(42)
data = []
for _ in range(1000):
    bhk = np.random.randint(1, 5)
    load = np.random.randint(500, 6000) # Watts
    temp = np.random.uniform(20, 50)    # Temperature (Celsius)
    sun_hours = np.random.uniform(4.0, 8.0) # Dhoop ke ghante (Rajasthan me 6-7 hrs hote h)
    
    base_capacity = load / 1000
    
    if temp > 25:
        base_capacity *= (1 + (temp - 25) * 0.005)
        
    base_capacity *= (6.0 / sun_hours) 
    
    final_capacity = base_capacity * 1.2
    final_capacity = round(max(1.0, final_capacity), 2)
    
    data.append([bhk, load, temp, sun_hours, final_capacity])

# 
df = pd.DataFrame(data, columns=['BHK', 'Load_W', 'Temp_C', 'Sun_Hours', 'Capacity_kW'])


X = df[['BHK', 'Load_W', 'Temp_C', 'Sun_Hours']]
y = df['Capacity_kW']

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

joblib.dump(model, 'solar_ml_model.pkl')
print("✅ Machine Learning Model successfully trained aur 'solar_ml_model.pkl' save ho gaya hai!")