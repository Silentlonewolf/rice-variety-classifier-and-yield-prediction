import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Rice Classifier & Yield Predictor", page_icon="🌾", layout="centered")

CLASS_NAMES = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]
SOIL_TYPES = ["Sandy Loam", "Clay Loam", "Alluvial", "Silt Loam"]


@st.cache_resource
def load_classifier():
    return tf.keras.models.load_model("resnet50_rice_model.keras")


@st.cache_resource
def load_yield_pipeline():
    return joblib.load("stage2_random_forest_pipeline.pkl")


classifier_model = load_classifier()
yield_pipeline = load_yield_pipeline()

st.title("🌾 Rice Variety Classification & Yield Prediction")
st.caption("Stage 1 classifies grain variety from images; Stage 2 estimates yield (t/ha) using a Random Forest trained on mock agronomic data.")

tab_cls, tab_yield = st.tabs(["1. Variety Classification", "2. Agronomic Yield Prediction"])

with tab_cls:
    st.write("Upload a rice grain image to classify its variety using the fine-tuned ResNet-50 model.")
    uploaded_file = st.file_uploader("Choose a rice grain image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)

        img_resized = image.resize((224, 224))
        img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = tf.keras.applications.resnet50.preprocess_input(img_array)

        with st.spinner("Classifying..."):
            predictions = classifier_model.predict(img_array, verbose=0)
            predicted_index = int(np.argmax(predictions[0]))
            predicted_class = CLASS_NAMES[predicted_index]
            confidence = float(predictions[0][predicted_index]) * 100

        st.session_state["detected_variety"] = predicted_class
        st.success(f"**Predicted Variety:** {predicted_class}")
        st.info(f"**Confidence:** {confidence:.2f}%")

        st.subheader("Class Probabilities")
        prob_dict = {CLASS_NAMES[i]: float(predictions[0][i]) * 100 for i in range(len(CLASS_NAMES))}
        st.bar_chart(prob_dict)

with tab_yield:
    st.write("Enter field conditions to estimate yield in tonnes per hectare (t/ha).")
    st.info("Note: Yield predictions come from a Random Forest pipeline trained on synthetic/mock agronomic data.")

    default_variety = st.session_state.get("detected_variety", CLASS_NAMES[0])
    default_idx = CLASS_NAMES.index(default_variety) if default_variety in CLASS_NAMES else 0

    variety = st.selectbox("Variety", CLASS_NAMES, index=default_idx)
    soil_type = st.selectbox("Soil Type", SOIL_TYPES)
    precip = st.number_input("Precipitation (mm)", min_value=0.0, max_value=3000.0, value=950.0, step=10.0)
    temp = st.number_input("Temperature (°C)", min_value=10.0, max_value=45.0, value=27.0, step=0.5)
    fert = st.number_input("Fertilizer (kg/ha)", min_value=0.0, max_value=500.0, value=160.0, step=5.0)

    if st.button("Predict Yield"):
        input_df = pd.DataFrame([{
            "Variety": variety,
            "Precipitation_mm": precip,
            "Temperature_C": temp,
            "Soil_Type": soil_type,
            "Fertilizer_kg_ha": fert,
        }])
        predicted_yield = float(yield_pipeline.predict(input_df)[0])
        st.success(f"**Estimated Yield:** {predicted_yield:.2f} t/ha")