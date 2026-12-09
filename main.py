import os
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="centered",
)

# HTML & CSS styling section
st.markdown(
    """
<style>
.header-box {
    background: linear-gradient(135deg, #0f4c81, #1b7fa8);
    padding: 24px 28px;
    border-radius: 14px;
    color: #ffffff;
    text-align: center;
    margin-bottom: 24px;
    box-shadow: 0 6px 18px rgba(15, 76, 129, 0.18);
}
.header-box h1 {
    margin: 0;
    font-size: 2rem;
    font-weight: 700;
}
.header-box p {
    margin: 8px 0 0 0;
    font-size: 0.98rem;
    opacity: 0.92;
}
.result-card {
    padding: 20px 24px;
    border-radius: 12px;
    margin-top: 20px;
    text-align: center;
    font-family: sans-serif;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
}
.result-positive {
    background-color: #fdecea;
    border-left: 6px solid #d93025;
    color: #7f1d1d;
}
.result-negative {
    background-color: #e6f4ea;
    border-left: 6px solid #1e8e3e;
    color: #14532d;
}
.result-card h2 {
    margin: 0 0 6px 0;
    font-size: 1.4rem;
}
.result-card p {
    margin: 0;
    font-size: 1rem;
}
.footer-box {
    margin-top: 32px;
    padding-top: 12px;
    border-top: 1px solid #e5e7eb;
    text-align: center;
    font-size: 0.85rem;
    color: #6b7280;
}
</style>
<div class="header-box">
    <h1>Diabetes Prediction System</h1>
    <p>Enter patient health metrics below to check the diabetes prediction.</p>
</div>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_and_train_model():
    """Load the diabetes dataset, fit scaler, and train LogisticRegression."""
    data_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "diabetes - diabetes.csv"
    )
    diabetes_dataset = pd.read_csv(data_path)

    x = diabetes_dataset.drop(columns="Outcome")
    y = diabetes_dataset["Outcome"]

    x_train, _, y_train, _ = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=2
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)

    model = LogisticRegression(max_iter=1000)
    model.fit(x_train_scaled, y_train)

    return model, scaler, list(x.columns)


model, scaler, feature_names = load_and_train_model()

with st.form("diabetes_input_form"):
    st.subheader("Patient Details")
    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input(
            "Pregnancies", min_value=0, max_value=20, value=0, step=1
        )
        glucose = st.number_input(
            "Glucose Level", min_value=0.0, max_value=300.0, value=110.0, step=1.0
        )
        blood_pressure = st.number_input(
            "Blood Pressure", min_value=0.0, max_value=200.0, value=72.0, step=1.0
        )
        skin_thickness = st.number_input(
            "Skin Thickness", min_value=0.0, max_value=150.0, value=20.0, step=1.0
        )

    with col2:
        insulin = st.number_input(
            "Insulin Level", min_value=0.0, max_value=900.0, value=80.0, step=1.0
        )
        bmi = st.number_input(
            "BMI", min_value=0.0, max_value=80.0, value=25.0, step=0.1, format="%.1f"
        )
        dpf = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            max_value=3.0,
            value=0.35,
            step=0.01,
            format="%.3f",
        )
        age = st.number_input("Age", min_value=1, max_value=120, value=30, step=1)

    submitted = st.form_submit_button("Predict Answer", use_container_width=True)

if submitted:
    user_values = [
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        dpf,
        age,
    ]
    input_df = pd.DataFrame([user_values], columns=feature_names)
    std_data = scaler.transform(input_df)

    prediction = model.predict(std_data)[0]
    probabilities = model.predict_proba(std_data)[0]
    confidence = probabilities[prediction] * 100

    if prediction == 1:
        st.markdown(
            f"""
<div class="result-card result-positive">
    <h2>Answer: The person is diabetic</h2>
    <p>Predicted probability: <strong>{confidence:.1f}%</strong></p>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
<div class="result-card result-negative">
    <h2>Answer: The person is not diabetic</h2>
    <p>Predicted probability: <strong>{confidence:.1f}%</strong></p>
</div>
""",
            unsafe_allow_html=True,
        )

st.markdown(
    """
<div class="footer-box">
    Diabetes Prediction System &bull; Powered by Logistic Regression &amp; Streamlit
</div>
""",
    unsafe_allow_html=True,
)

