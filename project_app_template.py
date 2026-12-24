"""Generic app for a graduation project.

Put this file next to the model.joblib created with make_bundle(...) and run:
    streamlit run project_app_template.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

@st.cache_resource
def load_bundle(file_name):
    return joblib.load(Path(__file__).parent / file_name)

st.set_page_config(page_title="Graduation project", layout="wide")

choice = st.sidebar.radio("نوع الفحص", ["فحص أولي", "فحوصات كاملة"])
file_name = "model.joblib" if choice == "فحص أولي" else "model_full.joblib"
bundle = load_bundle(file_name)
st.title(bundle["title"])
st.caption(f"Model quality on unseen data: {bundle['metric_text']}")      # TODO: explain your project in one sentence

inputs = {}
with st.sidebar.form("patient"):
    st.header("Inputs")
    for col in bundle["features"]:
        if col in bundle["choices"]:
            options = bundle["choices"][col]
            inputs[col] = st.selectbox(col, options, index=options.index(bundle["defaults"][col]), key=col)
        else:
            low, high = bundle["ranges"][col]
            inputs[col] = st.number_input(col, min_value=low, max_value=high, value=bundle["defaults"][col], key=col)
    st.form_submit_button("تطبيق")
row = pd.DataFrame([inputs])[bundle["features"]]
if bundle["task"] == "classification":
    model = bundle["model"]
    p_disease = model.predict_proba(row)[0, 1]          # احتمال المرض
    st.metric("احتمال وجود مرض في الشرايين التاجية", f"{p_disease:.0%}")
    if choice == "فحص أولي":
        if model.predict(row)[0] == 1:
                st.error(f"يُنصح بفحوصات إضافية (الاحتمال لا يقل عن عتبة {model.threshold:.0%})")
        else:
                st.success(f"احتمال منخفض (أقل من عتبة {model.threshold:.0%})")
    st.warning("⚠️ هذه النتيجة أداة مساعدة للطبيب وليست تشخيصاً طبياً. القرار النهائي للطبيب.")
elif bundle["task"] == "clustering":
    segment = int(bundle["model"].predict(row)[0])
    names = bundle.get("segment_names", {})                   # optional: {0: "Hotels & cafés", ...}
    st.metric("Segment", names.get(segment, f"Segment {segment}"))
else:
    st.metric(f"Predicted {bundle['target_name']}", f"{float(bundle['model'].predict(row)[0]):,.2f}")

# TODO: add one chart that helps the user understand the prediction (see session 10, step 4)
