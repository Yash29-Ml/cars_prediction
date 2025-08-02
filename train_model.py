import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv('car_data.csv')

# Drop unwanted columns
df = df.drop(columns=['name'])

# Categorical mappings
fuel_map = {'Petrol': 0, 'Diesel': 1, 'CNG': 2, 'LPG': 3, 'Electric': 4}
seller_map = {'Dealer': 0, 'Individual': 1, 'Trustmark Dealer': 2}
trans_map = {'Manual': 0, 'Automatic': 1}
owner_map = {
    'First Owner': 0,
    'Second Owner': 1,
    'Third Owner': 2,
    'Fourth & Above Owner': 3,
    'Test Drive Car': 4
}

# Apply mappings
df['fuel'] = df['fuel'].map(fuel_map)
df['seller_type'] = df['seller_type'].map(seller_map)
df['transmission'] = df['transmission'].map(trans_map)
df['owner'] = df['owner'].map(owner_map)

# Features & target
X = df.drop(columns=['selling_price'])
y = df['selling_price']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Save model
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

# Save scaler
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("✅ model.pkl and scaler.pkl created.")
