import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Universal Data Analyzer", layout="wide")

st.title("📊 Universal Dataset Analysis & Visualization App")

# File Upload
file = st.file_uploader("Upload your dataset (CSV or Excel)", type=["csv", "xlsx"])

if file is not None:
    # Load dataset
    if file.name.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)

    st.success("Dataset loaded successfully!")

    # Preview
    st.subheader("🔍 Dataset Preview")
    st.dataframe(df.head())

    # Dataset Info
    st.subheader("📌 Dataset Information")
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", df.isnull().sum().sum())

    # Data Types
    st.subheader("📂 Column Data Types")
    st.write(df.dtypes)

    # Missing Values
    st.subheader("❗ Missing Values")
    st.write(df.isnull().sum())

    # Numerical Columns
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()

    # Numerical Summary
    if num_cols:
        st.subheader("📈 Numerical Column Summary")
        st.write(df[num_cols].describe())

        # Histogram
        st.subheader("📊 Numerical Column Visualization")
        col = st.selectbox("Select numerical column", num_cols)
        fig, ax = plt.subplots()
        sns.histplot(df[col].dropna(), kde=True, ax=ax)
        st.pyplot(fig)

    # Categorical Summary
    if cat_cols:
        st.subheader("📉 Categorical Column Analysis")
        col = st.selectbox("Select categorical column", cat_cols)
        st.write(df[col].value_counts())

        fig, ax = plt.subplots()
        df[col].value_counts().plot(kind="bar", ax=ax)
        st.pyplot(fig)

    # Correlation Heatmap
    if len(num_cols) > 1:
        st.subheader("🔥 Correlation Heatmap")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)

else:
    st.info("Please upload a dataset to start analysis.")
