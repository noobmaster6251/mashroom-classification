import streamlit as st
import pandas as pd
import pickle

@st.cache_resource
def load_model():
    with open("mushroom_ada_pipeline.pkl", "rb") as f:
        model = pickle.load(f)
    return model

@st.cache_resource
def load_dataset():
    df = pd.read_csv("mushrooms.csv")
    return df

model = load_model()
df = load_dataset()

st.title("🍄 Mushroom Edibility Prediction App")
st.write("This app uses an AdaBoost classifier trained on the UCI Mushroom dataset "
         "to predict whether a mushroom is **edible** or **poisonous**.")

# All feature columns (exclude target 'class')
feature_cols = [col for col in df.columns if col != "class"]

st.subheader("Input Mushroom Features")

user_input = {}
for col in feature_cols:
    options = sorted(df[col].unique())
    user_input[col] = st.selectbox(col, options)

if st.button("Predict"):
    # Convert dict → DataFrame with 1 row
    input_df = pd.DataFrame([user_input])

    # Predict
    pred = model.predict(input_df)[0]

    # 'e' = edible, 'p' = poisonous
    if pred == "e":
        st.success("✅ The model predicts: **EDIBLE**")
    else:
        st.error("⚠️ The model predicts: **POISONOUS**")

    # Optional: predicted probabilities (if supported)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_df)[0]
        st.write("Prediction probabilities (edible / poisonous):", proba)
