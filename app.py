import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# ========== Load model and scaler ==========
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# ========== Page Config ==========
st.set_page_config(page_title="Diabetes Prediction System", page_icon="🩺", layout="wide")

# ========== Title and Description ==========
st.title("🩺 Diabetes Prediction Web App")
st.markdown("""
This application uses **Machine Learning (Random Forest)** to predict the likelihood of diabetes.  
You can test it using **real-time input** or **upload datasets** for bulk predictions.
""")

st.write("---")

# ========== Sidebar for Information ==========
st.sidebar.header("📊 About the Model")
st.sidebar.info("""
- **Algorithm:** Random Forest Classifier  
- **Accuracy:** ~85% (on test data)  
- **Dataset:** PIMA Indians Diabetes Dataset  
- **Developed By:** Your Name (Final Year Engineering Project)
""")

# ========== Input Section ==========
st.subheader("🧍‍♀️ Enter Patient Details")

col1, col2, col3, col4 = st.columns(4)

with col1:
    preg = st.number_input("Pregnancies", 0, 20, 0)
    skin = st.number_input("Skin Thickness", 0, 99, 20)

with col2:
    glucose = st.number_input("Glucose Level", 0, 200, 100)
    insulin = st.number_input("Insulin Level", 0, 900, 80)

with col3:
    bp = st.number_input("Blood Pressure", 0, 122, 70)
    bmi = st.number_input("BMI", 0.0, 70.0, 25.0)

with col4:
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 2.5, 0.5)
    age = st.number_input("Age", 10, 100, 30)

user_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
user_data_scaled = scaler.transform(user_data)

if st.button("🔍 Predict Diabetes Status"):
    prediction = model.predict(user_data_scaled)
    prob = model.predict_proba(user_data_scaled)[0][1] * 100  # probability
    if prediction[0] == 1:
        st.error(f"🚨 High chance of Diabetes ({prob:.2f}%)")
    else:
        st.success(f"✅ Low chance of Diabetes ({prob:.2f}%)")

st.write("---")

# ========== Upload CSV for Batch Predictions ==========
st.subheader("📂 Upload Dataset for Bulk Predictions")

uploaded_file = st.file_uploader("Upload CSV file (must have 8 columns like dataset)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("✅ File uploaded successfully!")
    st.dataframe(df.head())

    df_scaled = scaler.transform(df)
    preds = model.predict(df_scaled)
    df['Prediction'] = ["Diabetic" if p == 1 else "Not Diabetic" for p in preds]

    st.write("### 📋 Results:")
    st.dataframe(df)

    diabetic_count = df['Prediction'].value_counts()
    st.write("### 📊 Diabetes Distribution:")

    # Plot result chart
    fig, ax = plt.subplots()
    ax.bar(diabetic_count.index, diabetic_count.values)
    plt.title("Number of Diabetic vs Non-Diabetic Cases")
    plt.xlabel("Prediction")
    plt.ylabel("Count")
    st.pyplot(fig)
