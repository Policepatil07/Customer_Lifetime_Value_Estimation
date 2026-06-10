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
df.head()

df['Last_Purchase_Date'] = pd.to_datetime(df['Last_Purchase_Date'])
df['Total_Revenue'] = df['Total_Purchases'] * df['Avg_Purchase_Value']
today = datetime.today()

df['Recency_Days'] = (today - df['Last_Purchase_Date']).dt.days
df['Engagement_Score'] = (df['Website_Visits_Last_Month'] * df['Avg_Time_Per_Visit_Minutes'])
df['Churn_Flag'] = df['Churn'].map({'Yes': 1, 'No': 0})

rfm = df.groupby('CustomerID').agg({'Recency_Days': 'min','Total_Purchases': 'sum','Total_Revenue': 'sum'}).reset_index()

rfm.rename(columns={'Total_Purchases': 'Frequency','Total_Revenue': 'Monetary'}, inplace=True)
df['CLV_Simple'] = df['Total_Revenue'] * 3  # 3-year assumption

features = ['Age','Annual_Income_USD','Spending_Score','Total_Purchases','Avg_Purchase_Value','Website_Visits_Last_Month','Avg_Time_Per_Visit_Minutes','Satisfaction_Score','Engagement_Score','Churn_Flag']

X = df[features]
y = df['Total_Revenue']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

preds = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, preds))
df['Predicted_CLV'] = model.predict(X)

def segment(x):
    if x > df['Predicted_CLV'].quantile(0.8):
        return "High Value"
    elif x > df['Predicted_CLV'].quantile(0.5):
        return "Medium Value"
    else:
        return "Low Value"

df['CLV_Segment'] = df['Predicted_CLV'].apply(segment)

df[['CustomerID', 'Predicted_CLV', 'CLV_Segment']].head()

#visualisation
#CLV Distribution

plt.figure(figsize=(10,5))
sns.histplot(df['Predicted_CLV'], bins=30, kde=True, color='blue')

plt.title("Distribution of Predicted CLV")
plt.xlabel("CLV")
plt.ylabel("Number of Customers")
plt.show()

#CLV by Membership Status

plt.figure(figsize=(8,5))
sns.boxplot(x='Membership_Status', y='Predicted_CLV', data=df)

plt.title("CLV by Membership Status")
plt.show()

#CLV vs Income

plt.figure(figsize=(8,6))
sns.scatterplot(x='Annual_Income_USD',y='Predicted_CLV',hue='CLV_Segment',data=df)

plt.title("CLV vs Annual Income")
plt.show()

#CLV by Region

plt.figure(figsize=(10,5))
sns.barplot(x='Region', y='Predicted_CLV', data=df, estimator=np.mean)

plt.title("Average CLV by Region")
plt.xticks(rotation=45)
plt.show()

#Churn vs CLV

plt.figure(figsize=(7,5))
sns.boxplot(x='Churn', y='Predicted_CLV', data=df)

plt.title("CLV vs Churn Status")
plt.show()

#Engagement vs CLV

plt.figure(figsize=(8,6))
sns.scatterplot(x='Engagement_Score',y='Predicted_CLV',data=df,hue='CLV_Segment')

plt.title("Engagement vs CLV")
plt.show()

#CLV Segments

plt.figure(figsize=(6,4))
sns.countplot(x='CLV_Segment', data=df, palette='Set2')

plt.title("Customer Segments by CLV")
plt.show()

#Heatmap

plt.figure(figsize=(10,6))

corr = df[['Age','Annual_Income_USD','Total_Purchases','Avg_Purchase_Value','Website_Visits_Last_Month','Satisfaction_Score','Predicted_CLV']].corr()

sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

#Linear Regression

features = ['Age','Annual_Income_USD','Spending_Score','Total_Purchases','Avg_Purchase_Value','Website_Visits_Last_Month','Avg_Time_Per_Visit_Minutes','Satisfaction_Score','Engagement_Score']

X = df[features]
y = df['Total_Revenue']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)

pred = lr.predict(X_test)

print("MAE:", mean_absolute_error(y_test, pred))
print("R2:", r2_score(y_test, pred))

#Random Forest Regression

rf = RandomForestRegressor(n_estimators=200,random_state=42)
rf.fit(X_train, y_train)

pred = rf.predict(X_test)
print("MAE:", mean_absolute_error(y_test, pred))
print("R2:", r2_score(y_test, pred))

#Feature Importance

importances = rf.feature_importances_
feat_imp = pd.DataFrame({'Feature': features,'Importance': importances}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(8,5))
sns.barplot(x='Importance', y='Feature', data=feat_imp)
plt.title("Feature Importance for CLV Prediction")
plt.show()
