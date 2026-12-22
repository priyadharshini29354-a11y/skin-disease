import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import sqlite3
import json
import os
import urllib.parse
from pathlib import Path
from datetime import datetime
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="AI Skin Disease Detection", page_icon="🔬", layout="wide")
MODEL_PATH = "skin_model_500.h5"
CLASS_PATH = "class_indices.json"
DB_PATH = "skin_history.db"
IMAGE_SIZE = (128, 128)

DISEASE_INFO = {
    "Acne": {"name": "Acne", "description": "Pimples caused by oil, bacteria and hormonal changes. A common skin problem.", "advice": "Wash face twice daily with a mild cleanser. Do not pick pimples. Consult a dermatologist if severe.", "risk": "Medium"},
    "Psoriasis": {"name": "Psoriasis", "description": "Red, scaly patches caused by an immune system related chronic skin condition.", "advice": "Use moisturizer, avoid scratching. Consult a dermatologist for treatment.", "risk": "Medium"},
    "Bullous": {"name": "Bullous Disease", "description": "A condition where water-filled blisters appear on the skin.", "advice": "Do not burst the blisters. Consult a dermatologist immediately.", "risk": "High"},
    "Eczema": {"name": "Eczema", "description": "Itchy, dry and red skin caused by allergy or dryness.", "advice": "Use moisturizer regularly, avoid harsh soap. Consult a dermatologist.", "risk": "Medium"},
    "Rosacea": {"name": "Rosacea", "description": "Redness and small pimples on the face.", "advice": "Avoid spicy food and sun exposure. Consult a dermatologist.", "risk": "Medium"},
    "akiec": {"name": "Actinic Keratoses", "description": "Rough, scaly skin lesions that may need medical evaluation.", "advice": "Consult a qualified dermatologist for examination.", "risk": "Medium"},
    "bcc": {"name": "Basal Cell Carcinoma", "description": "A type of skin cancer that requires professional medical assessment.", "advice": "Seek prompt evaluation from a dermatologist.", "risk": "High"},
    "bkl": {"name": "Benign Keratosis-like Lesions", "description": "A group of generally benign skin lesions.", "advice": "A dermatologist can confirm the nature of the lesion.", "risk": "Low"},
    "df": {"name": "Dermatofibroma", "description": "A commonly benign skin growth.", "advice": "Get medical advice if it changes, grows, or causes discomfort.", "risk": "Low"},
    "mel": {"name": "Melanoma", "description": "A potentially serious form of skin cancer.", "advice": "Seek prompt professional medical evaluation.", "risk": "High"},
    "nv": {"name": "Melanocytic Nevi", "description": "Commonly known as moles; many are benign.", "advice": "Have changing or unusual moles checked by a dermatologist.", "risk": "Medium"},
    "vasc": {"name": "Vascular Lesions", "description": "Skin lesions associated with blood vessels.", "advice": "Consult a dermatologist for an accurate assessment.", "risk": "Medium"},
}

SKIN_CARE_TIPS = [
    "Use sunscreen SPF 30+ daily, 30 minutes before going outside",
    "Do not wash face with harsh soap - use a mild cleanser",
    "Do not scratch or pick the lesion",
    "Drink 2-3 litres of water daily",
    "Take a photo of the lesion weekly and check for changes",
    "Consult a dermatologist before trying any new cream or medicine",
]
SKIN_DIET_TIPS = [
    "Vitamin C rich foods - Orange, Lemon, Gooseberry, Guava",
    "Vitamin E - Almonds, Peanuts, Sunflower seeds",
    "Omega-3 - Fish, Flax seeds, Walnuts",
    "Antioxidants - Green leafy vegetables, Carrot, Beetroot, Tomato",
    "Avoid: Excess spicy, oily, junk food and sugar",
    "Curd / Buttermilk - Good for gut health and skin",
]

theme = st.sidebar.selectbox("Theme", ["Dark Theme", "Light Theme"])
if theme == "Dark Theme":
    st.markdown("""<style>
    .stApp{background-color:#0e1117;color:white}
    .stMarkdown, p, h1, h2, h3, label{color:white !important}
    div[data-testid="stMetric"]{background:#1f2937;border-radius:12px;padding:10px}
    div[data-testid="stAlert"] p{color:black !important}
    div[data-testid="stAlert"]{color:black !important}
    </style>""", unsafe_allow_html=True)

def create_database():
    c = sqlite3.connect(DB_PATH); cur = c.cursor()
    cur.execute("""CREATE TABLE IF NOT EXISTS history
    (id INTEGER PRIMARY KEY AUTOINCREMENT, image_name TEXT, prediction TEXT, confidence REAL, date_time TEXT)""")
    c.commit(); c.close()

def save_history(name, pred, conf):
    c = sqlite3.connect(DB_PATH); cur = c.cursor()
    cur.execute("INSERT INTO history (image_name,prediction,confidence,date_time) VALUES (?,?,?,?)",
                (name, pred, float(conf), datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    c.commit(); c.close()

def get_history():
    c = sqlite3.connect(DB_PATH)
    d = pd.read_sql_query("SELECT * FROM history ORDER BY id DESC", c)
    c.close(); return d
create_database()

def preprocess_image(image):
    image = image.convert("RGB").resize(IMAGE_SIZE)
    return np.expand_dims(np.array(image, dtype=np.float32)/255.0, axis=0)

def build_cnn(n):
    m = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(128,128,3)),
        tf.keras.layers.Conv2D(32,(3,3),activation="relu"), tf.keras.layers.MaxPooling2D((2,2)),
        tf.keras.layers.Conv2D(64,(3,3),activation="relu"), tf.keras.layers.MaxPooling2D((2,2)),
        tf.keras.layers.Conv2D(128,(3,3),activation="relu"), tf.keras.layers.MaxPooling2D((2,2)),
        tf.keras.layers.Flatten(), tf.keras.layers.Dense(128,activation="relu"),
        tf.keras.layers.Dropout(0.4), tf.keras.layers.Dense(n,activation="softmax")])
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

def find_dataset_images(folder):
    folder = Path(folder); mp = {}
    if not folder.exists(): raise FileNotFoundError(f"Image folder not found: {folder}")
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in [".jpg",".jpeg",".png"]:
            mp[p.stem]=str(p)
    return mp

def image_generator(paths, labels, batch_size=32):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    def load(path,label):
        d=tf.io.read_file(path); img=tf.io.decode_image(d,channels=3,expand_animations=False)
        img.set_shape([None,None,3]); img=tf.image.resize(img,IMAGE_SIZE); img=tf.cast(img,tf.float32)/255.0
        return img,label
    return ds.map(load,num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)

def train_model(csv_path, image_folder, epochs):
    csv_path=Path(csv_path)
    if not csv_path.exists(): raise FileNotFoundError("Metadata CSV not found")
    meta=pd.read_csv(csv_path); meta=meta.dropna(subset=["image_id","dx"]).copy()
    mp=find_dataset_images(image_folder); meta["image_path"]=meta["image_id"].map(mp)
    meta=meta.dropna(subset=["image_path"])
    if meta.empty: raise ValueError("No matching images found")
    cnt=meta["dx"].value_counts(); valid=cnt[cnt>=2].index
    meta=meta[meta["dx"].isin(valid)].copy()
    enc=LabelEncoder(); meta["label"]=enc.fit_transform(meta["dx"])
    paths=meta["image_path"].astype(str).values; labels=meta["label"].astype("int32").values
    tp,vp,tl,vl=train_test_split(paths,labels,test_size=0.2,random_state=42,stratify=labels)
    model=build_cnn(len(enc.classes_))
    hist=model.fit(image_generator(tp,tl),validation_data=image_generator(vp,vl),epochs=int(epochs),
                   callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=2,restore_best_weights=True)])
    model.save(MODEL_PATH)
    with open(CLASS_PATH,"w") as f: json.dump({str(i):str(c) for i,c in enumerate(enc.classes_)},f)
    return hist,len(meta),len(enc.classes_)

@st.cache_resource
def load_trained_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASS_PATH): return None
    m=tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_PATH) as f: mp=json.load(f)
    return m,mp

st.title("🔬 AI-Based Skin Disease Detection System")
st.write("Skin lesion image classification using Python, CNN and Machine Learning.")
st.warning("⚠️ Educational and research prototype only. This app is NOT medically validated. This is NOT a diagnosis. Please consult a dermatologist.")

menu = st.sidebar.radio("Navigation", ["Home","Upload Skin Image","Train CNN Model","Disease Information","Prediction History","Skin Care & Diet Tips"])

if menu=="Home":
    st.header("Home Page")
    st.write("Welcome! Upload a skin image, the AI will predict the category with Top 3 scores and health tips.")
    c1,c2,c3=st.columns(3)
    c1.metric("Project Type","AI / ML"); c2.metric("Model","CNN"); c3.metric("Dataset","HAM10000")
    st.subheader("Total 11 Features")
    st.write("1.Image Upload | 2.AI Prediction | 3.Confidence Score | 4.Top 3 Scores | 5.Disease Info | 6.Medical Disclaimer | 7.Dark Theme UI | 8.WhatsApp Share | 9.Skin Care Tips | 10.Emergency Alert | 11.Skin Diet Tips")
    st.subheader("🧴 Quick Skin Care Tip")
    st.info(SKIN_CARE_TIPS[0])
    st.subheader("🥗 Quick Diet Tip")
    st.success(SKIN_DIET_TIPS[0])

elif menu=="Upload Skin Image":
    st.header("Skin Image Upload")
    uploaded = st.file_uploader("Choose a skin lesion image", type=["jpg","jpeg","png"])
    if uploaded is not None:
        img = Image.open(uploaded)
        st.image(img, caption="Selected image", width=300)
        st.write("Image is resized to 128 x 128 and pixel values are normalized between 0 and 1.")
        if st.button("Predict Skin Lesion Category"):
            try:
                loaded = load_trained_model()
                if loaded is None:
                    st.error("CNN model not found. First train the model in Train CNN Model page.")
                else:
                    model, cmap = loaded
                    probs = model.predict(preprocess_image(img), verbose=0)[0]
                    idx = int(np.argmax(probs)); code = cmap[str(idx)]
                    conf = float(probs[idx]*100)
                    disease = DISEASE_INFO.get(code, {"name":code,"description":"No additional information available.","advice":"Consult a qualified dermatologist.","risk":"Medium"})
                    st.subheader("Prediction Result")
                    st.success(f"Predicted: {disease['name']} ({code})")
                    st.metric("Model Confidence", f"{conf:.2f}%")
                    st.progress(min(max(conf/100,0,1),1.0))
                    st.caption("This score is the model output, not the probability that a person has a disease.")
                    if disease["risk"]=="High" or (code=="mel" and conf>=60) or (code=="bcc" and conf>=60):
                        st.error("🚨 EMERGENCY ALERT: High-risk category detected! Please consult a dermatologist within 24-48 hours. Do not delay!")
                    elif disease["risk"]=="Medium":
                        st.warning("⚠️ MEDIUM RISK: Please consult a dermatologist within 1 week.")
                    else:
                        st.success("✅ LOW RISK detected, but consult a doctor if it changes.")
                    st.subheader("Disease Information")
                    st.write(disease["description"]); st.info(disease["advice"])
                    st.subheader("Top 3 Scores")
                    order = np.argsort(probs)[::-1][:3]
                    top=[]
                    for i in order:
                        cc=cmap[str(int(i))]; top.append({"Category":DISEASE_INFO.get(cc,{}).get("name",cc),"Model Score (%)":round(float(probs[i]*100),2)})
                    st.dataframe(pd.DataFrame(top), width='stretch')
                    st.bar_chart(pd.DataFrame(top).set_index("Category"))
                    st.subheader("🧴 Skin Care Tips")
                    for t in SKIN_CARE_TIPS: st.write("- "+t)
                    st.subheader("🥗 Skin Diet Tips")
                    for t in SKIN_DIET_TIPS: st.write("- "+t)
                    msg = f"AI Skin Detection Result: {disease['name']} - Confidence {conf:.2f}% . This is NOT a diagnosis, please consult dermatologist. App: https://skin-disease-xcp4uyhqrckgzbqhjdccxc.streamlit.app/"
                    wa = "https://wa.me/?text=" + urllib.parse.quote(msg)
                    st.link_button("📲 Share Result on WhatsApp", wa)
                    save_history(uploaded.name, disease["name"], conf)
                    st.success("Prediction saved in history.")
                    st.warning("Disclaimer: Educational prototype only. Doctor advice is final.")
            except Exception as e:
                st.error(f"Prediction error: {e}")

elif menu=="Train CNN Model":
    st.header("CNN Model Training")
    csv_path=st.text_input("Metadata CSV path", value="HAM10000_metadata.csv")
    image_folder=st.text_input("Image folder path", value="HAM10000_images")
    epochs=st.slider("Epochs",1,20,5)
    if st.button("Start CNN Training"):
        try:
            with st.spinner("Training..."):
                hist,ic,cc=train_model(csv_path,image_folder,epochs)
            st.success("Training completed!")
            st.write(f"Images: {ic} | Classes: {cc}")
            c1,c2=st.columns(2)
            c1.metric("Train Acc", f"{hist.history['accuracy'][-1]*100:.2f}%")
            c2.metric("Val Acc", f"{hist.history['val_accuracy'][-1]*100:.2f}%")
            st.line_chart(pd.DataFrame({"Train":hist.history["accuracy"],"Val":hist.history["val_accuracy"]}))
        except Exception as e: st.error(f"Training error: {e}")

elif menu=="Disease Information":
    st.header("Skin Lesion Category Information")
    for code, d in DISEASE_INFO.items():
        with st.expander(d["name"]):
            st.write("**Code:**",code); st.write("**Description:**",d["description"]); st.write("**Guidance:**",d["advice"]); st.write("**Risk:**",d["risk"])
    st.caption("HAM10000 covers 7 categories only.")

elif menu=="Prediction History":
    st.header("Prediction History")
    h=get_history()
    if h.empty: st.info("No history yet.")
    else: st.dataframe(h, width='stretch')

elif menu=="Skin Care & Diet Tips":
    st.header("🧴 Skin Care Tips")
    for t in SKIN_CARE_TIPS: st.write("- "+t)
    st.header("🥗 Skin Diet Tips")
    for t in SKIN_DIET_TIPS: st.write("- "+t)
    st.warning("Tips only - For medical advice, please consult a dermatologist.")
    
