"""
Titanic Survival Predictor — Streamlit app
INFO 648 CRISP-DM Mini Project

Run locally:
    pip install streamlit scikit-learn pandas
    streamlit run app.py
"""
import pickle
import pandas as pd
import streamlit as st

# ---------- Page setup ----------
st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")
st.title("🚢 Titanic Survival Predictor")
st.caption("INFO 648 — CRISP-DM mini project. Random Forest classifier trained on Pclass, Sex, Age, and Fare.")


# ---------- Load model (cached) ----------
@st.cache_resource
def load_model():
    with open("titanic_model.pkl", "rb") as f:
        return pickle.load(f)


model = load_model()


# ---------- Inputs ----------
st.subheader("Passenger details")

col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox(
        "Ticket class (Pclass)",
        options=[1, 2, 3],
        index=2,
        help="1 = First (upper), 2 = Second (middle), 3 = Third (lower)",
    )
    sex = st.radio("Sex", options=["male", "female"], horizontal=True)

with col2:
    age = st.slider("Age", min_value=0, max_value=100, value=30, step=1)
    fare = st.number_input(
        "Fare (£, 1912 pounds)", min_value=0.0, max_value=600.0, value=32.0, step=1.0
    )

# ---------- Predict ----------
if st.button("Predict survival", type="primary"):
    X_new = pd.DataFrame(
        [{"Pclass": str(pclass), "Sex": sex, "Age": age, "Fare": fare}]
    )

    pred = model.predict(X_new)[0]
    proba = model.predict_proba(X_new)[0]
    survive_prob = proba[1]

    st.divider()
    if pred == 1:
        st.success(f"### ✅ Predicted: **Survived**")
    else:
        st.error(f"### ❌ Predicted: **Did not survive**")

    st.metric("Estimated probability of survival", f"{survive_prob:.1%}")
    st.progress(float(survive_prob))

    with st.expander("Input summary"):
        st.write(X_new)

# ---------- Footer ----------
st.divider()
st.caption(
    "Model: scikit-learn Pipeline (OneHotEncoder + RandomForestClassifier, n_estimators=200, max_depth=6). "
    "Test-set performance: Accuracy 0.82 · Precision 0.82 · Recall 0.68."
)
