import streamlit as st
import numpy as np
import pickle

st.set_page_config(
    page_title="Thyroid Anomaly Screening",
    layout="wide"
)

# Load model artifacts
scaler = pickle.load(open("scaler.pkl", "rb"))
model = pickle.load(open("isolation_forest.pkl", "rb"))

st.title("🩺 Thyroid Disease Anomaly Detection")
st.markdown(
    """
    **Unsupervised Clinical Screening Tool**  
    This application flags patients with *potentially abnormal thyroid patterns*
    using multivariate anomaly detection.  
    *Not a diagnostic system — supports clinical review only.*
    """
)

st.sidebar.header("Patient Information")

def yes_no(val):
    return 1 if val == "Yes" else 0

# Demographics
age = st.sidebar.slider("Age (Normalized 0–1)", 0.0, 1.0, 0.5)
sex = 1 if st.sidebar.selectbox("Sex", ["Male", "Female"]) == "Female" else 0

# Clinical flags
on_thyroxine = yes_no(st.sidebar.selectbox("On Thyroxine?", ["No","Yes"]))
query_on_thyroxine = yes_no(st.sidebar.selectbox("Query on Thyroxine?", ["No","Yes"]))
on_antithyroid_medication = yes_no(st.sidebar.selectbox("Anti-Thyroid Medication?", ["No","Yes"]))
sick = yes_no(st.sidebar.selectbox("Currently Sick?", ["No","Yes"]))
pregnant = yes_no(st.sidebar.selectbox("Pregnant?", ["No","Yes"]))
thyroid_surgery = yes_no(st.sidebar.selectbox("Thyroid Surgery?", ["No","Yes"]))
I131_treatment = yes_no(st.sidebar.selectbox("I131 Treatment?", ["No","Yes"]))
query_hypothyroid = yes_no(st.sidebar.selectbox("Query Hypothyroid?", ["No","Yes"]))
query_hyperthyroid = yes_no(st.sidebar.selectbox("Query Hyperthyroid?", ["No","Yes"]))
lithium = yes_no(st.sidebar.selectbox("Lithium Usage?", ["No","Yes"]))
goitre = yes_no(st.sidebar.selectbox("Goitre?", ["No","Yes"]))
tumor = yes_no(st.sidebar.selectbox("Tumor?", ["No","Yes"]))
hypopituitary = yes_no(st.sidebar.selectbox("Hypopituitary?", ["No","Yes"]))
psych = yes_no(st.sidebar.selectbox("Psych Treatment?", ["No","Yes"]))

st.sidebar.subheader("Hormone Measurements")

TSH = st.sidebar.number_input("TSH", 0.0, 100.0, 2.0)
T3 = st.sidebar.number_input("T3", 0.0, 10.0, 1.5)
TT4 = st.sidebar.number_input("TT4", 0.0, 300.0, 100.0)
T4U = st.sidebar.number_input("T4U", 0.0, 300.0, 100.0)
FTI = st.sidebar.number_input("FTI", 0.0, 300.0, 100.0)

# Create input vector
input_data = np.array([[
    age, sex, on_thyroxine, query_on_thyroxine,
    on_antithyroid_medication, sick, pregnant,
    thyroid_surgery, I131_treatment,
    query_hypothyroid, query_hyperthyroid,
    lithium, goitre, tumor, hypopituitary, psych,
    TSH, T3, TT4, T4U, FTI
]])

# Scale input
input_scaled = scaler.transform(input_data)

# Predict
anomaly_score = -model.decision_function(input_scaled)[0]
prediction = model.predict(input_scaled)[0]

st.subheader("Screening Result")

if prediction == -1:
    st.error("Potential Thyroid Anomaly Detected")
    st.markdown(
        """
        **Clinical Guidance:**  
        • Abnormal multivariate hormone pattern detected  
        • Recommend endocrinology review  
        • Prioritize TSH, TT4, and FTI interpretation
        """
    )
else:
    st.success("Thyroid Pattern Appears Normal")
    st.markdown(
        """
        **Clinical Guidance:**  
        • No significant anomaly detected  
        • Continue routine monitoring
        """
    )

st.metric("Anomaly Score", round(anomaly_score, 3))

st.caption(
    "Model: Isolation Forest | Approach: Unsupervised Anomaly Detection | "
    "Labels are not used during training."
)

