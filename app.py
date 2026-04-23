import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("data/healthcare_dataset-1.csv")

# Title
st.title("Healthcare Analytics Dashboard")

# Filter
country = st.selectbox("Select Country", df["Country"].unique())
disease = st.selectbox("Select Disease", df["Disease"].unique())
filtered_df = df[
    (df["Country"] == country) &
    (df["Disease"] == disease)
]

# KPI Cards (move UP)
st.subheader("Key Metrics")
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Cases", int(filtered_df["Cases"].sum()))

with col2:
    st.metric("Deaths", int(filtered_df["Deaths"].sum()))

with col3:
    st.metric("Recovered", int(filtered_df["Recovered"].sum()))

# Dataset Preview
st.subheader("Dataset Preview")
st.write(df.head())

# Bar Chart
#st.subheader("Top 5 Countries by Cases")
#top = filtered_df.groupby("Country")["Cases"].sum().sort_values(ascending=False).head(5)

#fig, ax = plt.subplots()
#top.plot(kind="bar", ax=ax)
#st.pyplot(fig)

# Line Chart
st.subheader("Cases Over Time")
time = filtered_df.groupby("Date")["Cases"].sum()

fig2, ax2 = plt.subplots()
time.plot(ax=ax2)
st.pyplot(fig2)

from sklearn.linear_model import LinearRegression
import numpy as np

st.subheader("Future Prediction")

# Prepare data
time_data = filtered_df.groupby("Date")["Cases"].sum().reset_index()

# Convert Date to numbers
time_data["Date"] = range(len(time_data))

X = time_data[["Date"]]
y = time_data["Cases"]

# Train model
model = LinearRegression()
model.fit(X, y)
#predict past, if we not using this line , we cant show the past data in graph in graphing creating phase of actual vs predict
y_pred = model.predict(X)

# Predict next 5 steps
future = np.array(range(len(X), len(X) + 10)).reshape(-1, 1)
predictions = model.predict(future)

st.write("Predicted Cases (Next 10 Days):", predictions)

#create graph for actual vs predicated data
#import matplotlib.pyplot as plt

st.subheader("Prediction Graph (Past vs Future)")

fig, ax = plt.subplots()

# Actual data
ax.plot(X, y, label="Actual Data")

# Model prediction (past fit)
ax.plot(X, y_pred, linestyle="dashed", label="Model Fit")

# Future prediction
ax.plot(future, predictions, linestyle="dotted", label="Future Prediction")
ax.set_xlabel("Time (index)")
ax.set_ylabel("Cases")
ax.legend()
st.pyplot(fig)