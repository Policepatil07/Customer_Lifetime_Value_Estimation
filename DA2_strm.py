import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import streamlit as st

df = pd.read_csv("clve.csv")

st.set_page_config(page_title="CLV Dashboard", layout="wide")
st.title("📊 Customer Lifetime Value (CLV) Dashboard")

df = pd.read_csv("clve.csv")  

df['Total_Revenue'] = df['Total_Purchases'] * df['Avg_Purchase_Value']
df['Engagement_Score'] = df['Website_Visits_Last_Month'] * df['Avg_Time_Per_Visit_Minutes']
df['Churn_Flag'] = df['Churn'].map({'Yes': 1, 'No': 0})

features = ['Age','Annual_Income_USD','Spending_Score','Total_Purchases','Avg_Purchase_Value','Website_Visits_Last_Month','Avg_Time_Per_Visit_Minutes','Satisfaction_Score','Engagement_Score','Churn_Flag']

X = df[features]
y = df['Total_Revenue']

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X, y)

df['Predicted_CLV'] = model.predict(X)


st.sidebar.header("Filters")
region = st.sidebar.multiselect("Region",df['Region'].unique(),default=df['Region'].unique())
membership = st.sidebar.multiselect("Membership Status",df['Membership_Status'].unique(),default=df['Membership_Status'].unique())
filtered_df = df[(df['Region'].isin(region)) &(df['Membership_Status'].isin(membership))]

st.subheader("📌 Key Metrics")

col1, col2, col3 = st.columns(3)

col1.metric("Customers", len(filtered_df))
col2.metric("Avg CLV", round(filtered_df['Predicted_CLV'].mean(), 2))
col3.metric("Total Revenue", round(filtered_df['Total_Revenue'].sum(), 2))

st.subheader("📈 CLV Distribution")

fig, ax = plt.subplots()
sns.histplot(filtered_df['Predicted_CLV'], bins=30, kde=True, ax=ax)
st.pyplot(fig)

st.subheader("🌍 CLV by Region")

fig, ax = plt.subplots()
sns.barplot(x='Region', y='Predicted_CLV', data=filtered_df, ax=ax)
plt.xticks(rotation=45)
st.pyplot(fig)

st.subheader("⚠️ Churn vs CLV")

fig, ax = plt.subplots()
sns.boxplot(x='Churn', y='Predicted_CLV', data=filtered_df, ax=ax)
st.pyplot(fig)

st.subheader("📋 Top Customers by CLV")
st.dataframe(filtered_df.sort_values("Predicted_CLV", ascending=False)[['CustomerID', 'Predicted_CLV', 'Total_Revenue', 'Region', 'Membership_Status', 'Churn']])
