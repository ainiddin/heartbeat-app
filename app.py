from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from features import add_features  # noqa: F401  (needed to load the saved pipeline)

st.set_page_config(page_title="HeartBeat: Heart Disease Predictor", page_icon="❤️")


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "model.joblib")


model = load_model()

st.title("❤️ HeartBeat: Heart Disease Predictor")
st.write(
    "Enter the results of a patient's heart check-up. The app predicts whether the patient "
    "has heart disease. Model: Logistic Regression trained on the UCI Heart Disease "
    "(Cleveland) dataset, 303 patients. Team 55."
)

# Ready-made examples for the live demo (real patients from our test set)
EXAMPLES = {
    "Custom (enter your own)": None,
    "Test patient 62: has heart disease": dict(age=58, sex=1, cp=4, trestbps=128, chol=216, fbs=0, restecg=2,
                                              thalach=131, exang=1, oldpeak=2.2, slope=2, ca=3, thal=7),
    "Test patient 89: healthy": dict(age=51, sex=0, cp=3, trestbps=130, chol=256, fbs=0, restecg=2,
                                     thalach=149, exang=0, oldpeak=0.5, slope=1, ca=0, thal=3),
    "Test patient 292: borderline (model is wrong)": dict(age=44, sex=1, cp=4, trestbps=120, chol=169, fbs=0,
                                                          restecg=0, thalach=144, exang=1, oldpeak=2.8, slope=3,
                                                          ca=0, thal=6),
}
DEFAULT = EXAMPLES["Test patient 89: healthy"]

choice = st.selectbox("Load an example patient", list(EXAMPLES))
v = EXAMPLES[choice] or DEFAULT
key = choice  # new widget keys when the example changes, so the values refresh

CP = {1: "1 - Typical angina", 2: "2 - Atypical angina", 3: "3 - Non-anginal pain", 4: "4 - Asymptomatic"}
RESTECG = {0: "0 - Normal", 1: "1 - ST-T wave abnormality", 2: "2 - Left ventricular hypertrophy"}
SLOPE = {1: "1 - Upsloping", 2: "2 - Flat", 3: "3 - Downsloping"}
THAL = {3: "3 - Normal", 6: "6 - Fixed defect", 7: "7 - Reversible defect"}


def pick(label, options, value, help=None):
    keys = list(options)
    return st.selectbox(label, keys, index=keys.index(value), format_func=options.get,
                        help=help, key=label + key)


col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age (years)", 20, 100, v["age"], key="age" + key)
    sex = pick("Sex", {0: "Female", 1: "Male"}, v["sex"])
    cp = pick("Chest pain type (cp)", CP, v["cp"])
    trestbps = st.number_input("Resting blood pressure, mm Hg (trestbps)", 80, 220, v["trestbps"],
                               key="trestbps" + key)
    chol = st.number_input("Cholesterol, mg/dl (chol)", 100, 600, v["chol"], key="chol" + key)
    fbs = pick("Fasting blood sugar > 120 mg/dl (fbs)", {0: "No", 1: "Yes"}, v["fbs"])
    restecg = pick("Resting ECG (restecg)", RESTECG, v["restecg"])
with col2:
    thalach = st.number_input("Max heart rate during exercise (thalach)", 60, 220, v["thalach"],
                              key="thalach" + key)
    exang = pick("Chest pain during exercise (exang)", {0: "No", 1: "Yes"}, v["exang"])
    oldpeak = st.slider("ST depression during exercise (oldpeak)", 0.0, 6.5, float(v["oldpeak"]), 0.1,
                        key="oldpeak" + key)
    slope = pick("Slope of ST segment (slope)", SLOPE, v["slope"])
    ca = st.slider("Major vessels coloured by fluoroscopy (ca)", 0, 3, v["ca"], key="ca" + key)
    thal = pick("Thallium stress test (thal)", THAL, v["thal"])

if st.button("Predict", type="primary", use_container_width=True):
    X = pd.DataFrame([dict(age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol, fbs=fbs,
                           restecg=restecg, thalach=thalach, exang=exang, oldpeak=oldpeak,
                           slope=slope, ca=ca, thal=thal)])
    pred = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0, 1])
    if pred == 1:
        st.error(f"Prediction: Heart disease (probability {proba:.1%})")
    else:
        st.success(f"Prediction: No heart disease (probability of disease {proba:.1%})")
    st.progress(proba, text=f"Probability of heart disease: {proba:.1%} (threshold 50%)")

st.caption(
    "Model quality: test accuracy 0.8525, test F1 0.8475, 5-fold CV F1 0.8151 ± 0.0109. "
    "This is a student project, not a medical tool."
)
