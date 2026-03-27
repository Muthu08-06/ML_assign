import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans

st.title("💰 Financial ML Dashboard")

# Load dataset
df = pd.read_csv("financial_data.csv")

# -----------------------------
# DATA PREVIEW
# -----------------------------
st.subheader("📂 Dataset Preview")
st.dataframe(df.head())

# -----------------------------
# 📊 GRAPHS SECTION
# -----------------------------
st.subheader("📊 Data Visualization")

# 1. Expense Distribution
fig1 = plt.figure()
plt.hist(df['Expense'], bins=10)
plt.xlabel("Expense")
plt.ylabel("Frequency")
plt.title("Expense Distribution")
st.pyplot(fig1)

# 2. Price vs Expense
fig2 = plt.figure()
plt.scatter(df['Price'], df['Expense'])
plt.xlabel("Price")
plt.ylabel("Expense")
plt.title("Price vs Expense")
st.pyplot(fig2)

# -----------------------------
# ENCODING
# -----------------------------
le = LabelEncoder()
df['Particulars'] = le.fit_transform(df['Particulars'])

X = df[['Particulars', 'Price', 'Quantity']]

# -----------------------------
# LINEAR REGRESSION
# -----------------------------
st.subheader("📈 Linear Regression")

y_reg = df['Expense']

X_train, X_test, y_train, y_test = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

reg_model = LinearRegression()
reg_model.fit(X_train, y_train)

st.write("Regression Accuracy:", reg_model.score(X_test, y_test))

# -----------------------------
# DECISION TREE
# -----------------------------
st.subheader("📊 Decision Tree Classification")

df['HighExpense'] = df['Expense'].apply(lambda x: 1 if x > 3000 else 0)

y_clf = df['HighExpense']

X_train, X_test, y_train, y_test = train_test_split(
    X, y_clf, test_size=0.2, random_state=42
)

clf_model = DecisionTreeClassifier()
clf_model.fit(X_train, y_train)

st.write("Classification Accuracy:", clf_model.score(X_test, y_test))

# -----------------------------
# USER INPUT
# -----------------------------
st.subheader("🔍 Predict")

price = st.number_input("Enter Price", value=50)
quantity = st.number_input("Enter Quantity", value=5)
particular = st.selectbox("Select Particular", le.classes_)

particular_encoded = le.transform([particular])[0]

if st.button("Predict Expense"):
    pred = reg_model.predict([[particular_encoded, price, quantity]])
    st.success(f"Predicted Expense: ₹ {pred[0]:.2f}")

if st.button("Check High Expense"):
    pred2 = clf_model.predict([[particular_encoded, price, quantity]])

    if pred2[0] == 1:
        st.error("⚠️ High Expense")
    else:
        st.success("✅ Normal Expense")

# -----------------------------
# CLUSTERING GRAPH (BONUS 🔥)
# -----------------------------
st.subheader("📊 Clustering (KMeans)")

kmeans = KMeans(n_clusters=3)
df['Cluster'] = kmeans.fit_predict(df[['Price', 'Quantity']])

fig3 = plt.figure()
plt.scatter(df['Price'], df['Quantity'], c=df['Cluster'])
plt.xlabel("Price")
plt.ylabel("Quantity")
plt.title("Transaction Clusters")
st.pyplot(fig3)