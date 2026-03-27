import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest

st.title("💰 Unsupervised Learning Dashboard")

# -----------------------------
# LOAD DATA (WITH ERROR CHECK)
# -----------------------------
try:
    df = pd.read_csv("financial_data.csv")
    st.success("✅ Data Loaded Successfully")
except Exception as e:
    st.error(f"Error loading file: {e}")
    st.stop()

# Show dataset
st.subheader("📂 Dataset")
st.dataframe(df.head())

# -----------------------------
# ENCODING
# -----------------------------
le = LabelEncoder()
df['Particulars'] = le.fit_transform(df['Particulars'])

X = df[['Particulars', 'Price', 'Quantity']]

# -----------------------------
# K-MEANS CLUSTERING
# -----------------------------
st.subheader("📊 K-Means Clustering")

try:
    kmeans = KMeans(n_clusters=3, random_state=42)
    df['Cluster'] = kmeans.fit_predict(X)

    fig1 = plt.figure()
    plt.scatter(df['Price'], df['Quantity'], c=df['Cluster'])
    plt.xlabel("Price")
    plt.ylabel("Quantity")
    plt.title("Clusters")

    st.pyplot(fig1)

except Exception as e:
    st.error(f"KMeans Error: {e}")

# -----------------------------
# ISOLATION FOREST
# -----------------------------
st.subheader("🚨 Anomaly Detection")

try:
    iso = IsolationForest(contamination=0.1, random_state=42)
    df['Anomaly'] = iso.fit_predict(X)

    df['Anomaly'] = df['Anomaly'].apply(lambda x: "Anomaly" if x == -1 else "Normal")

    normal = df[df['Anomaly'] == "Normal"]
    anomaly = df[df['Anomaly'] == "Anomaly"]

    fig2 = plt.figure()
    plt.scatter(normal['Price'], normal['Quantity'])
    plt.scatter(anomaly['Price'], anomaly['Quantity'])
    plt.xlabel("Price")
    plt.ylabel("Quantity")
    plt.title("Anomaly Detection")

    st.pyplot(fig2)

except Exception as e:
    st.error(f"Isolation Forest Error: {e}")