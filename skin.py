import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import sqlite3
import json
import os
from pathlib import Path
from datetime import datetime
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Skin Disease Detection",
    page_icon="🔬",
    layout="wide"
)

MODEL_PATH = "skin_model_500.h5"
CLASS_PATH = "class_indices.json"
DB_PATH = "skin_history.db"
IMAGE_SIZE = (128, 128)

DISEASE_INFO = {
    "akiec": {
        "name": "Actinic Keratoses",
        "description": "A category of rough, scaly skin lesions that may need medical evaluation.",
        "advice": "Consult a qualified dermatologist for examination."
    },
    "bcc": {
        "name": "Basal Cell Carcinoma",
        "description": "A type of skin cancer that requires professional medical assessment.",
        "advice": "Seek prompt evaluation from a dermatologist."
    },
    "bkl": {
        "name": "Benign Keratosis-like Lesions",
        "description": "A group of generally benign skin lesions.",
        "advice": "A dermatologist can confirm the nature of the lesion."
    },
    "df": {
        "name": "Dermatofibroma",
        "description": "A commonly benign skin growth.",
        "advice": "Get medical advice if it changes, grows, or causes discomfort."
    },
    "mel": {
        "name": "Melanoma",
        "description": "A potentially serious form of skin cancer.",
        "advice": "Seek prompt professional medical evaluation."
    },
    "nv": {
        "name": "Melanocytic Nevi",
        "description": "Commonly known as moles; many are benign.",
        "advice": "Have changing or unusual moles checked by a dermatologist."
    },
    "vasc": {
        "name": "Vascular Lesions",
        "description": "Skin lesions associated with blood vessels.",
        "advice": "Consult a dermatologist for an accurate assessment."
    }
}

# --------------------------------------------------
# DATABASE
# --------------------------------------------------

def create_database():
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_name TEXT,
            prediction TEXT,
            confidence REAL,
            date_time TEXT
        )
    """)
    connection.commit()
    connection.close()

def save_history(image_name, prediction, confidence):
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()
    cursor.execute("""
        INSERT INTO history
        (image_name, prediction, confidence, date_time)
        VALUES (?, ?, ?, ?)
    """, (
        image_name,
        prediction,
        float(confidence),
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))
    connection.commit()
    connection.close()

def get_history():
    connection = sqlite3.connect(DB_PATH)
    data = pd.read_sql_query(
        "SELECT * FROM history ORDER BY id DESC",
        connection
    )
    connection.close()
    return data

create_database()

# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)
    image_array = np.array(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

# --------------------------------------------------
# CNN MODEL
# --------------------------------------------------

def build_cnn(number_of_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(128, 128, 3)),
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(number_of_classes, activation="softmax")
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# --------------------------------------------------
# DATASET IMAGE LOADING
# --------------------------------------------------

def find_dataset_images(image_folder):
    image_folder = Path(image_folder)
    image_map = {}
    if not image_folder.exists():
        raise FileNotFoundError(f"Image folder not found: {image_folder}")
    for path in image_folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            image_map[path.stem] = str(path)
    return image_map

def image_generator(paths, labels, batch_size=32):
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    def load_image(path, label):
        image_data = tf.io.read_file(path)
        image = tf.io.decode_image(image_data, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE)
        image = tf.cast(image, tf.float32) / 255.0
        return image, label
    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset

# --------------------------------------------------
# CNN MODEL TRAINING
# --------------------------------------------------

def train_model(csv_path, image_folder, epochs):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")
    metadata = pd.read_csv(csv_path)
    required_columns = {"image_id", "dx"}
    if not required_columns.issubset(metadata.columns):
        raise ValueError("CSV must contain image_id and dx columns.")
    metadata = metadata.dropna(subset=["image_id", "dx"]).copy()
    image_map = find_dataset_images(image_folder)
    metadata["image_path"] = metadata["image_id"].map(image_map)
    metadata = metadata.dropna(subset=["image_path"])
    if metadata.empty:
        raise ValueError("No matching images found. Check the image folder.")
    class_counts = metadata["dx"].value_counts()
    valid_classes = class_counts[class_counts >= 2].index
    metadata = metadata[metadata["dx"].isin(valid_classes)].copy()
    if metadata["dx"].nunique() < 2:
        raise ValueError("At least two classes with two images each are needed.")
    encoder = LabelEncoder()
    metadata["label"] = encoder.fit_transform(metadata["dx"])
    paths = metadata["image_path"].astype(str).values
    labels = metadata["label"].astype("int32").values
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    train_data = image_generator(train_paths, train_labels)
    val_data = image_generator(val_paths, val_labels)
    model = build_cnn(len(encoder.classes_))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        )
    ]
    history = model.fit(
        train_data, validation_data=val_data,
        epochs=int(epochs), callbacks=callbacks
    )
    model.save(MODEL_PATH)
    class_mapping = {
        str(index): str(class_name)
        for index, class_name in enumerate(encoder.classes_)
    }
    with open(CLASS_PATH, "w") as file:
        json.dump(class_mapping, file)
    return history, len(metadata), len(encoder.classes_)

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_trained_model():
    if not os.path.exists(MODEL_PATH):
        return None
    if not os.path.exists(CLASS_PATH):
        return None
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_PATH, "r") as file:
        class_mapping = json.load(file)
    return model, class_mapping

# --------------------------------------------------
# WEBSITE HEADER
# --------------------------------------------------

st.title("🔬 AI-Based Skin Disease Detection System")
st.write("Skin lesion image classification using Python, CNN and Machine Learning.")
st.warning(
    "Educational and research prototype only. "
    "This application is not medically validated and "
    "must not be used to diagnose skin conditions or "
    "replace a dermatologist."
)

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

menu = st.sidebar.radio(
    "Navigation",
    ["Home", "Upload Skin Image", "Train CNN Model", "Disease Information", "Prediction History"]
)

# --------------------------------------------------
# FEATURE 1: HOME PAGE
# --------------------------------------------------

if menu == "Home":
    st.header("Home Page")
    st.write("""
    Welcome to the AI-Based Skin Disease Detection System.
    This project uses image preprocessing and a
    Convolutional Neural Network (CNN) to classify
    selected skin lesion image categories.
    **Main technologies:**
    - Python
    - Streamlit
    - TensorFlow / Keras
    - CNN
    - HAM10000 dataset
    - SQLite database
    """)
    col1, col2, col3 = st.columns(3)
    col1.metric("Project Type", "AI / ML")
    col2.metric("Model", "CNN")
    col3.metric("Dataset", "HAM10000")

# --------------------------------------------------
# FEATURE 2, 3, 5, 6, 7: IMAGE PREDICTION
# --------------------------------------------------

elif menu == "Upload Skin Image":
    st.header("Skin Image Upload")
    uploaded_file = st.file_uploader(
        "Choose a skin lesion image",
        type=["jpg", "jpeg", "png"]
    )
    if uploaded_file is not None:
        original_image = Image.open(uploaded_file)
        st.subheader("Uploaded Image")
        st.image(original_image, caption="Selected image", width=300)
        st.subheader("Image Preprocessing")
        processed_image = original_image.convert("RGB").resize(IMAGE_SIZE)
        st.image(processed_image, caption="Resized image (128 x 128)", width=200)
        st.write("Image resized to 128 x 128 pixels and pixel values normalized between 0 and 1.")
        if st.button("Predict Skin Lesion Category"):
            try:
                loaded = load_trained_model()
                if loaded is None:
                    st.error("CNN model not found. First train the model in the Train CNN Model page.")
                else:
                    model, class_mapping = loaded
                    input_image = preprocess_image(original_image)
                    probabilities = model.predict(input_image, verbose=0)[0]
                    predicted_index = int(np.argmax(probabilities))
                    predicted_code = class_mapping[str(predicted_index)]
                    confidence = float(probabilities[predicted_index] * 100)
                    disease = DISEASE_INFO.get(
                        predicted_code,
                        {
                            "name": predicted_code,
                            "description": "No additional information available.",
                            "advice": "Consult a qualified dermatologist."
                        }
                    )
                    st.subheader("Prediction Result")
                    st.success(f"Predicted category: {disease['name']}")
                    st.subheader("Confidence Score")
                    st.metric("Model confidence", f"{confidence:.2f}%")
                    st.progress(min(max(confidence / 100, 0.0), 1.0))
                    st.caption("This score is the model's output, not the probability that a person has a disease.")
                    st.subheader("Disease Information")
                    st.write(disease["description"])
                    st.info(disease["advice"])
                    st.warning("This prediction is not a diagnosis. Please consult a dermatologist.")
                    save_history(uploaded_file.name, disease["name"], confidence)
                    st.success("Prediction saved in history.")
                    st.subheader("All Class Scores")
                    score_data = []
                    for index, probability in enumerate(probabilities):
                        code = class_mapping[str(index)]
                        name = DISEASE_INFO.get(code, {}).get("name", code)
                        score_data.append({
                            "Category": name,
                            "Model Score (%)": round(float(probability * 100), 2)
                        })
                    st.dataframe(
                        pd.DataFrame(score_data),
                        width='stretch'
                    )
            except Exception as error:
                st.error(f"Prediction error: {error}")

# --------------------------------------------------
# FEATURE 4: CNN MODEL TRAINING
# --------------------------------------------------

elif menu == "Train CNN Model":
    st.header("CNN Model Training")
    st.write("Use the HAM10000 metadata CSV and the folder containing its skin lesion images.")
    csv_path = st.text_input("Metadata CSV path", value="HAM10000_metadata.csv")
    image_folder = st.text_input("Image folder path", value="HAM10000_images")
    epochs = st.slider("Number of training epochs", min_value=1, max_value=20, value=5)
    st.info("Training may take several minutes or longer depending on your laptop.")
    if st.button("Start CNN Training"):
        try:
            with st.spinner("Training CNN model. Please wait..."):
                training_history, image_count, class_count = train_model(csv_path, image_folder, epochs)
            st.success("CNN model training completed!")
            st.write(f"Images used for training and validation: {image_count}")
            st.write(f"Number of lesion categories: {class_count}")
            final_accuracy = training_history.history["accuracy"][-1]
            final_val_accuracy = training_history.history["val_accuracy"][-1]
            col1, col2 = st.columns(2)
            col1.metric("Final Training Accuracy", f"{final_accuracy * 100:.2f}%")
            col2.metric("Final Validation Accuracy", f"{final_val_accuracy * 100:.2f}%")
            st.subheader("Training Accuracy")
            accuracy_data = pd.DataFrame({
                "Epoch": range(1, len(training_history.history["accuracy"]) + 1),
                "Training Accuracy": training_history.history["accuracy"],
                "Validation Accuracy": training_history.history["val_accuracy"]
            }).set_index("Epoch")
            st.line_chart(accuracy_data)
            st.subheader("Training Loss")
            loss_data = pd.DataFrame({
                "Training Loss": training_history.history["loss"],
                "Validation Loss": training_history.history["val_loss"]
            })
            st.line_chart(loss_data)
            st.warning("These are experimental dataset metrics. They do not establish clinical accuracy or suitability for medical diagnosis.")
        except Exception as error:
            st.error(f"Training error: {error}")

# --------------------------------------------------
# FEATURE 8: DISEASE INFORMATION
# --------------------------------------------------

elif menu == "Disease Information":
    st.header("Skin Lesion Category Information")
    st.write("The HAM10000 dataset contains seven selected skin lesion categories.")
    for code, details in DISEASE_INFO.items():
        with st.expander(details["name"]):
            st.write("**Dataset category:**", code)
            st.write("**Description:**", details["description"])
            st.write("**General guidance:**", details["advice"])
    st.caption("HAM10000 covers these seven lesion categories; it does not represent every skin disease.")

# --------------------------------------------------
# FEATURE 9: PREDICTION HISTORY
# --------------------------------------------------

elif menu == "Prediction History":
    st.header("Prediction History")
    history_data = get_history()
    if history_data.empty:
        st.info("No prediction history available yet.")
    else:
        st.dataframe(
            history_data,
            width='stretch'
        )