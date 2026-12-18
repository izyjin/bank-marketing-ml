"""Streamlit app: predict whether a bank customer will subscribe to a term deposit.

Run locally:  streamlit run app.py
"""

import joblib
import pandas as pd
import streamlit as st

import features  # noqa: F401  (needed so joblib can load the custom preprocessing steps)

st.set_page_config(page_title="Term Deposit Predictor", page_icon="🏦", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()

JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
        "self-employed", "services", "student", "technician", "unemployed"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

EXAMPLES = {
    "Example 1: returning customer": dict(
        age=35, job="management", marital="single", education="tertiary", default="no",
        balance=2000, housing="no", loan="no", contact="cellular", day=15, month="oct",
        campaign=1, contacted_before="yes", pdays=90, previous=2, poutcome="success"),
    "Example 2: new customer with loans": dict(
        age=40, job="blue-collar", marital="married", education="secondary", default="no",
        balance=300, housing="yes", loan="yes", contact="unknown", day=15, month="may",
        campaign=3, contacted_before="no", pdays=90, previous=1, poutcome="failure"),
}
DEFAULTS = EXAMPLES["Example 2: new customer with loans"] | {
    "job": "technician", "housing": "no", "loan": "no", "contact": "cellular", "balance": 1000, "campaign": 1}

for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def load_example(name):
    for key, value in EXAMPLES[name].items():
        st.session_state[key] = value
    st.session_state.pop("result", None)


# ---------- Header ----------
st.title("🏦 Term Deposit Predictor")
st.write(
    "A Portuguese bank calls its customers to offer a term deposit. "
    "Enter a customer's details, and our model predicts whether this customer will **subscribe (yes)** or **not (no)**."
)
st.caption("Team 44 · Introduction to Machine Learning, KBTU · Logistic Regression trained on the UCI Bank Marketing dataset")

c1, c2 = st.columns(2)
for col, name in zip((c1, c2), EXAMPLES):
    col.button(name, on_click=load_example, args=(name,), use_container_width=True)

# ---------- Inputs ----------
st.subheader("Customer")
a, b = st.columns(2)
a.number_input("Age", min_value=18, max_value=95, step=1, key="age")
b.selectbox("Job", JOBS, key="job")
a, b = st.columns(2)
a.selectbox("Marital status", ["single", "married", "divorced"], key="marital")
b.selectbox("Education", ["primary", "secondary", "tertiary", "unknown"], key="education")

st.subheader("Finances")
a, b = st.columns(2)
a.number_input("Average yearly balance (€)", min_value=-10000, max_value=110000, step=100, key="balance")
b.radio("Has credit in default?", ["no", "yes"], horizontal=True, key="default")
a, b = st.columns(2)
a.radio("Has a housing loan?", ["no", "yes"], horizontal=True, key="housing")
b.radio("Has a personal loan?", ["no", "yes"], horizontal=True, key="loan")

st.subheader("This campaign")
a, b = st.columns(2)
a.selectbox("Contact type", ["cellular", "telephone", "unknown"], key="contact")
b.number_input("Calls in this campaign", min_value=1, max_value=63, step=1, key="campaign")
a, b = st.columns(2)
a.selectbox("Month of last contact", MONTHS, key="month")
b.number_input("Day of month of last contact", min_value=1, max_value=31, step=1, key="day")

st.subheader("Previous campaign")
st.radio("Was the customer contacted in a previous campaign?", ["no", "yes"], horizontal=True, key="contacted_before")
if st.session_state["contacted_before"] == "yes":
    a, b, c = st.columns(3)
    a.number_input("Days since last contact", min_value=1, max_value=900, step=1, key="pdays")
    b.number_input("Number of previous contacts", min_value=1, max_value=300, step=1, key="previous")
    c.selectbox("Result of previous campaign", ["success", "failure", "other"], key="poutcome")

# ---------- Prediction ----------
st.write("")
if st.button("Predict", type="primary", use_container_width=True):
    s = st.session_state
    before = s["contacted_before"] == "yes"
    customer = pd.DataFrame([{
        "age": s["age"], "job": s["job"], "marital": s["marital"], "education": s["education"],
        "default": s["default"], "balance": s["balance"], "housing": s["housing"], "loan": s["loan"],
        "contact": s["contact"], "day": s["day"], "month": s["month"], "campaign": s["campaign"],
        "pdays": s["pdays"] if before else -1,
        "previous": s["previous"] if before else 0,
        "poutcome": s["poutcome"] if before else "unknown",
    }])
    s["result"] = float(model.predict_proba(customer)[0, 1])

if "result" in st.session_state:
    p = st.session_state["result"]
    if p >= 0.5:
        st.success(f"### Prediction: YES, the customer will subscribe\nProbability of “yes”: **{p:.0%}**")
    else:
        st.error(f"### Prediction: NO, the customer will not subscribe\nProbability of “yes”: **{p:.0%}**")
    st.progress(p)
    st.caption("The model says “yes” when the probability is 50% or higher. "
               "On average, only 11.7% of customers say “yes”.")

with st.expander("About the model"):
    st.markdown(
        """
- **Model:** Logistic Regression (our best model by 5-fold cross-validation F1).
- **Data:** UCI Bank Marketing, 44,923 customers; 80% for training, 20% for testing.
- **Test results for the “yes” class:** precision 0.65, recall 0.19, F1 0.29; accuracy 0.89.
- **In plain words:** when the model says “yes”, it is right about 65% of the time,
  but it finds only about 19 of every 100 real subscribers.
- **Limitation:** the model relies mostly on the result of the previous campaign,
  so it rarely predicts “yes” for new customers.
- The call duration is not used, because it is known only after the call.
"""
    )
