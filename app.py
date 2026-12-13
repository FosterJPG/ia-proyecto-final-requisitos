import re
import joblib
import pandas as pd
import streamlit as st


def limpiar(texto):
    texto = texto.lower()
    texto = re.sub(r"[^a-z0-9]+", " ", texto)
    return texto.strip()


modelo = joblib.load("modelo.joblib")

st.title("Clasificador de requisitos de software")
st.write("Clasifica un requisito escrito en inglés como Funcional, Seguridad, Rendimiento o Usabilidad mediante Naive Bayes y Bag of Words.")

requisito = st.text_area("Requisito", placeholder="The system shall ...")

if st.button("Clasificar"):
    texto = limpiar(requisito)
    if not texto:
        st.warning("Escribe un requisito.")
    elif modelo[0].transform([texto]).nnz == 0:
        st.warning("El requisito no contiene palabras del vocabulario del modelo. Escríbelo en inglés.")
    else:
        st.success(f"Categoría predicha: {modelo.predict([texto])[0]}")
        probabilidades = pd.Series(modelo.predict_proba([texto])[0], index=modelo.classes_, name="Probabilidad").rename_axis("Categoría")
        st.bar_chart(probabilidades)
        st.dataframe(probabilidades.sort_values(ascending=False).map("{:.2%}".format))
