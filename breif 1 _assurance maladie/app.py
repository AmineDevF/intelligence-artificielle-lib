"""
Application Streamlit — Estimation des charges d'assurance maladie.

Lancement :
    streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st

# Configuration de la page
st.set_page_config(page_title="Estimation des charges d'assurance")

st.title("Estimation des charges d'assurance maladie")
st.write(
    "Renseignez les informations ci-dessous, puis cliquez sur **Estimer** "
    "pour obtenir une estimation du coût médical annuel."
)


# On charge le modèle une seule fois (mise en cache)
@st.cache_resource
def charger_modele():
    return joblib.load("assurance_maladie.joblib")


try:
    modele = charger_modele()
except FileNotFoundError:
    st.error(
        "Le fichier 'modele_assurance.joblib' est introuvable. "
        "Exécute d'abord le notebook assurance_maladie.ipynb pour créer le modèle."
    )
    st.stop()


# Formulaire de saisie
st.subheader("Informations de l'assuré")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Âge", min_value=18, max_value=100, value=30)
    bmi = st.number_input("IMC (BMI)", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
    children = st.number_input("Nombre d'enfants", min_value=0, max_value=10, value=0, step=1)

with col2:
    sex = st.selectbox("Sexe", ["male", "female"])
    smoker = st.selectbox("Fumeur ?", ["no", "yes"])
    region = st.selectbox(
        "Région", ["southwest", "southeast", "northwest", "northeast"]
    )


if st.button("Estimer les charges"):
    # On met les données saisies dans un DataFrame (mêmes colonnes que l'entraînement)
    donnees = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region,
    }])

    prediction = modele.predict(donnees)[0]

    st.success(f"Charge estimée : **{prediction:,.2f}**")

    if smoker == "yes":
        st.info("Astuce : le statut de fumeur augmente fortement les charges estimées.")
