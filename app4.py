import streamlit as st
from transformers import pipeline

# Page Configuration
st.set_page_config(page_title="Smart Healthcare Diagnosis Assistant")

st.title("🏥 Smart Healthcare Diagnosis Assistant")
st.write("Generate diagnosis reasoning using Self-Consistency Prompting")

# Load AI Model
@st.cache_resource
def load_model():
    generator = pipeline(
        "text-generation",
        model="gpt2"
    )
    return generator

generator = load_model()

# User Inputs
symptoms = st.text_area(
    "Enter Patient Symptoms",
    height=200,
    placeholder="Example: Fever, cough, headache, fatigue..."
)

age = st.number_input(
    "Patient Age",
    min_value=1,
    max_value=120,
    value=25
)

medical_history = st.text_area(
    "Medical History",
    height=100,
    placeholder="Example: Diabetes, hypertension, asthma..."
)

# Analyze Button
if st.button("Generate Diagnosis"):

    if symptoms.strip() == "":
        st.warning("Please enter symptoms.")
    else:

        prompt = f"""
You are an AI Healthcare Diagnosis Assistant.

Use Self-Consistency Prompting to generate multiple diagnosis paths.

Patient Information:
- Age: {age}
- Symptoms: {symptoms}
- Medical History: {medical_history}

Tasks:
1. Generate multiple possible diagnoses
2. Compare symptom consistency
3. Identify the most probable disease
4. Recommend medical tests
5. Suggest basic treatment recommendations
6. Mention risk factors

Provide a detailed healthcare analysis report.
"""

        with st.spinner("Analyzing Patient Data..."):
            response = generator(
                prompt,
                max_length=500,
                do_sample=True,
                temperature=0.7
            )

        result = response[0]["generated_text"]

        st.subheader("📋 Diagnosis Report")
        st.write(result)
