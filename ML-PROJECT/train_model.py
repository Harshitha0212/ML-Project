import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Load dataset
df = pd.read_csv("Metro_Interstate_Traffic_Volume.csv")

# Preprocessing
df = df.dropna()
df['date_time'] = pd.to_datetime(df['date_time'])

df['hour'] = df['date_time'].dt.hour
df['day'] = df['date_time'].dt.day
df['month'] = df['date_time'].dt.month

le = LabelEncoder()
df['weather_main'] = le.fit_transform(df['weather_main'])

# Features and target
X = df[['hour', 'day', 'month', 'temp', 'clouds_all', 'weather_main']]
y = df['traffic_volume']

# Save scaler for the LSTM model
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
pickle.dump(scaler, open('scaler.pkl', 'wb'))

# Train Linear Regression
linear_model = LinearRegression()
linear_model.fit(X, y)
pickle.dump(linear_model, open('linear_model.pkl', 'wb'))
print("Linear Regression model saved successfully")

# Train Random Forest Regressor
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X, y)
pickle.dump(rf_model, open('rf_model.pkl', 'wb'))
print("Random Forest model saved successfully")

# Train a simple LSTM model
X_lstm = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))

lstm_model = Sequential([
    LSTM(64, input_shape=(X_lstm.shape[1], X_lstm.shape[2]), activation='tanh'),
    Dense(32, activation='relu'),
    Dense(1)
])

lstm_model.compile(optimizer='adam', loss='mse')
lstm_model.fit(X_lstm, y, epochs=15, batch_size=64, verbose=1)
lstm_model.save('lstm_model.h5')
print("LSTM model saved successfully")