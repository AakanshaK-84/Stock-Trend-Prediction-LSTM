import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

# ==============================
# IMPORTS
# ==============================
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

load_model = tf.keras.models.load_model


# ==============================
# APP TITLE
# ==============================
st.title("📈 Stock Trend Prediction Using LSTM")

start = "2010-01-01"
end = "2019-12-31"

user_input = st.text_input("Enter Stock Ticker", "AAPL")

# ==============================
# LOAD DATA
# ==============================
df = yf.download(user_input, start=start, end=end)

if df.empty:
    st.error("Invalid ticker or no data found.")
    st.stop()

# ==============================
# DATA DESCRIPTION
# ==============================
st.subheader("Data Description (2010–2019)")
st.write(df.describe())

# ==============================
# VISUALIZATION 1
# ==============================
st.subheader("Closing Price vs Time")

fig = plt.figure(figsize=(12,6))
plt.plot(df["Close"])
plt.xlabel("Time")
plt.ylabel("Price")
st.pyplot(fig)

# ==============================
# VISUALIZATION 2
# ==============================
st.subheader("Closing Price with 100 Moving Average")

ma100 = df.Close.rolling(100).mean()

fig = plt.figure(figsize=(12,6))
plt.plot(ma100, label="100 MA")
plt.plot(df.Close, label="Close Price")
plt.legend()
st.pyplot(fig)

# ==============================
# VISUALIZATION 3
# ==============================
st.subheader("Closing Price with 100MA & 200MA")

ma200 = df.Close.rolling(200).mean()

fig = plt.figure(figsize=(12,6))
plt.plot(ma100, "r", label="100 MA")
plt.plot(ma200, "g", label="200 MA")
plt.plot(df.Close, "b", label="Close")
plt.legend()
st.pyplot(fig)

# ==============================
# TRAIN TEST SPLIT
# ==============================
data_training = pd.DataFrame(df["Close"][0:int(len(df)*0.70)])
data_testing = pd.DataFrame(df["Close"][int(len(df)*0.70):])

# ==============================
# SCALING
# ==============================
scaler = MinMaxScaler(feature_range=(0,1))
data_training_array = scaler.fit_transform(data_training)

# ==============================
# LOAD MODEL (LEGACY SAFE)
# ==============================
try:
    model = load_model(
        "keras_model.h5",
        compile=False
    )
    st.success("✅ Model loaded successfully")

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# ==============================
# PREPARE TEST DATA
# ==============================
past_100_days = data_training.tail(100)

final_df = pd.concat([past_100_days, data_testing], ignore_index=True)

input_data = scaler.transform(final_df)

x_test = []
y_test = []

for i in range(100, input_data.shape[0]):
    x_test.append(input_data[i-100:i])
    y_test.append(input_data[i, 0])

x_test = np.array(x_test)
y_test = np.array(y_test)

# ==============================
# PREDICTION
# ==============================
y_pred = model.predict(x_test, verbose=0)

# Inverse scaling
scale_factor = 1 / scaler.scale_[0]

y_pred = y_pred * scale_factor
y_test = y_test * scale_factor

# ==============================
# RESULT GRAPH
# ==============================
st.subheader("Prediction vs Original")

fig2 = plt.figure(figsize=(12,6))
plt.plot(y_test, "b", label="Original Price")
plt.plot(y_pred, "r", label="Predicted Price")
plt.xlabel("Time")
plt.ylabel("Price")
plt.legend()
st.pyplot(fig2)