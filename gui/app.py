
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import nltk
from nltk.corpus import stopwords
from PIL import Image

from pathlib import Path

BASE = Path(__file__).parent

st.set_page_config(
    page_title="ML Intelligence Hub",
    page_icon="🤖",
    layout="wide"
)

# ---------- STYLE ----------
st.markdown("""
<style>
.stApp {
    background: #0b1120;
    color: #f1f5f9;
}
section[data-testid="stSidebar"] {
    background: #111827;
}
div.stButton > button {
    background: #6366f1;
    color: white;
    border-radius: 10px;
    border: none;
    height: 45px;
    font-weight: bold;
}
div.stButton > button:hover {
    background: #4f46e5;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ---------- LOAD MODELS ----------
@st.cache_resource
def load_models():
    car = joblib.load(BASE / "car_price_model.joblib")
    fruits = joblib.load(BASE / "fruits_360_best_pipeline.pkl")

    svm = joblib.load(BASE / "spam_svm_model.pkl")
    lr = joblib.load(BASE / "spam_lr_model.pkl")
    if not hasattr(lr, "multi_class"):
        lr.multi_class = "auto"
    vectorizer = joblib.load(BASE / "tfidf_vectorizer.pkl")

    return car, fruits, svm, lr, vectorizer


# ---------- TEXT PROCESSING ----------
@st.cache_resource
def get_stopwords():
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    words = text.strip().split()
    sw = get_stopwords()
    return " ".join(w for w in words if w not in sw)


# ---------- SIDEBAR ----------
st.sidebar.title("🤖 ML Intelligence Hub")
st.sidebar.caption("Machine Learning Projects")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Car Price Prediction",
        "Fruit Classification",
        "Spam Detection"
    ]
)


# ---------- HOME ----------
if page == "Home":

    st.title("🤖 ML Intelligence Hub")
    st.subheader("One Platform. Three Machine Learning Solutions.")

    st.write(
        "Explore our machine learning models "
        "through one interactive dashboard."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Project 01", "Regression")
        st.markdown("### 🚗")
        st.write("Used Car Price Prediction")

    with c2:
        st.metric("Project 02", "Classification")
        st.markdown("### 🍎")
        st.write("Fruit Image Classification")

    with c3:
        st.metric("Project 03", "NLP")
        st.markdown("### 💬")
        st.write("SMS Spam Detection")

    st.divider()
    st.info("Choose a project from the sidebar to get started.")


# Load models only when a prediction page is opened
elif page in [
    "Car Price Prediction",
    "Fruit Classification",
    "Spam Detection"
]:

    try:
        car_bundle, fruit_bundle, svm, lr, vectorizer = load_models()

    except Exception as e:
        st.error(f"Model loading error: {e}")
        st.stop()


    # ---------- CAR PRICE ----------
    if page == "Car Price Prediction":

        st.title("🚗 Used Car Price Prediction")
        st.write("Enter the car specifications to estimate its price.")

        options = car_bundle["options"]
        feature_columns = car_bundle["feature_columns"]

        with st.form("car_form"):

            st.subheader("Car Information")

            c1, c2 = st.columns(2)

            with c1:
                brand = st.selectbox("Brand", options["brand"])

                models = car_bundle["brand_model_options"].get(
                    brand, options["model"]
                )
                model = st.selectbox("Model", models)

                year = st.number_input(
                    "Model Year", 1974, 2026, 2020
                )

                mileage = st.number_input(
                    "Mileage (miles)", 0, 1000000, 30000
                )

                hp = st.number_input(
                    "Horsepower", 0.0, 2000.0, 250.0
                )

            with c2:
                engine_size = st.number_input(
                    "Engine Size (L)", 0.0, 15.0, 2.0
                )

                cylinders = st.number_input(
                    "Cylinders", 0.0, 20.0, 4.0
                )

                fuel = st.selectbox(
                    "Fuel Type", options["fuel_type"]
                )

                transmission = st.selectbox(
                    "Transmission", options["transmission"]
                )

                exterior = st.selectbox(
                    "Exterior Color", options["ext_col"]
                )

                interior = st.selectbox(
                    "Interior Color", options["int_col"]
                )

            accident = st.selectbox(
                "Accident History",
                [0.0, 1.0],
                format_func=lambda x: (
                    "None reported" if x == 0
                    else "At least one accident"
                )
            )

            clean_title = st.selectbox(
                "Clean Title", options["clean_title"]
            )

            submitted = st.form_submit_button(
                "Predict Car Price",
                use_container_width=True
            )

        if submitted:

            row = {
                "brand": brand,
                "model": model,
                "milage": mileage,
                "fuel_type": fuel,
                "transmission": transmission,
                "ext_col": exterior,
                "int_col": interior,
                "clean_title": clean_title,
                "age": 2026 - year,
                "HP": hp,
                "Engine_Size": engine_size,
                "Cylinders": cylinders,
                "accident": accident
            }

            input_df = pd.DataFrame([row])

            input_df = input_df.reindex(
                columns=feature_columns
            )

            try:
                transformed = car_bundle["preprocessor"].transform(
                    input_df
                )

                prediction = car_bundle["model"].predict(
                    transformed
                )[0]

                st.success("Prediction completed!")

                st.metric(
                    "Estimated Car Price",
                    f"${prediction:,.2f}"
                )

                st.caption(
                    f"Model used: KNN | Best K: {car_bundle['best_k']}"
                )

            except Exception as e:
                st.error(f"Prediction error: {e}")


    # ---------- FRUIT CLASSIFICATION ----------
    elif page == "Fruit Classification":

        st.title("🍎 Fruit Image Classification")
        st.write("Upload a fruit image to classify it.")

        uploaded = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded:

            image = Image.open(uploaded).convert("RGB")

            st.image(
                image,
                caption="Uploaded Image",
                width=350
            )

            if st.button("Classify Image"):

                # Same preprocessing as the notebook:
                # RGB -> 64x64 -> /255 -> flatten

                img = image.resize((64, 64))
                img_array = np.asarray(img) / 255.0
                img_array = img_array.flatten().reshape(1, -1)

                pca = fruit_bundle["pca_transformer"]
                model = fruit_bundle["best_model"]
                classes = fruit_bundle["class_names"]

                try:
                    transformed = pca.transform(img_array)

                    prediction = model.predict(transformed)[0]
                    probabilities = model.predict_proba(transformed)[0]

                    predicted_class = classes[int(prediction)]
                    confidence = float(np.max(probabilities))

                    st.success(f"Predicted Fruit: {predicted_class}")

                    st.metric(
                        "Prediction Confidence",
                        f"{confidence * 100:.2f}%"
                    )

                    probability_df = pd.DataFrame({
                        "Fruit": classes,
                        "Probability": probabilities
                    }).sort_values(
                        "Probability", ascending=False
                    )

                    st.subheader("Class Probabilities")

                    st.bar_chart(
                        probability_df.set_index("Fruit")
                    )

                except Exception as e:
                    st.error(f"Classification error: {e}")


    # ---------- SPAM DETECTION ----------
    elif page == "Spam Detection":

        st.title("💬 SMS Spam Detection")

        st.write(
            "Enter a message and detect whether it is Spam or Ham."
        )

        message = st.text_area(
            "Enter your SMS message",
            placeholder="Type your message here..."
        )

        selected_model = st.selectbox(
            "Select Machine Learning Model",
            ["SVM", "Logistic Regression"]
        )

        if st.button("Analyze Message"):

            if not message.strip():
                st.warning("Please enter a message.")

            else:

                try:
                    processed = clean_text(message)

                    vector = vectorizer.transform([processed])

                    if selected_model == "SVM":
                        prediction = svm.predict(vector)[0]
                        confidence = None
                    else:
                        prediction = lr.predict(vector)[0]
                        probabilities = lr.predict_proba(vector)[0]
                        confidence = float(np.max(probabilities))

                    if int(prediction) == 1:

                        st.error("🚨 SPAM MESSAGE")

                    else:

                        st.success("✅ HAM MESSAGE (Legitimate)")

                    if confidence is not None:
                        st.metric(
                            "Prediction Confidence",
                            f"{confidence * 100:.2f}%"
                        )
                    else:
                        st.info(
                            "SVM prediction does not provide "
                            "probability confidence."
                        )

                    st.write("Selected Model:", selected_model)

                except Exception as e:
                    st.error(f"Detection error: {e}")
