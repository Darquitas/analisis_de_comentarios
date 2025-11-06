# streamlit_sentiment_app_fixed.py
import streamlit as st
import pandas as pd
import re
from collections import Counter
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
import unicodedata

st.set_page_config(layout="wide", page_title="Sentiment Analysis App (fix)")

# --- NLTK downloads (si faltan) ---
nltk_data = ["punkt", "stopwords"]
for pkg in nltk_data:
    try:
        nltk.data.find(f"tokenizers/{pkg}" if pkg == "punkt" else f"corpora/{pkg}")
    except Exception:
        nltk.download(pkg)

# Stopwords español + inglés
stop_words = set(stopwords.words("spanish")) | set(stopwords.words("english"))

# Función para normalizar y quitar acentos
def strip_accents(text):
    text = unicodedata.normalize("NFD", text)
    text = "".join([ch for ch in text if not unicodedata.combining(ch)])
    return text

def preprocess_text(text):
    """
    Retorna (cleaned_string, token_list)
    - Minusculas
    - Quita URLs y caracteres no-letras (con soporte acentos)
    - Quita stopwords EN/ES
    - NOTA: no se realiza lematizacion en español aquí. Para lematizacion en español
      se recomienda usar spaCy con 'es_core_news_sm' o similar.
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    # normalizar acentos para la comparacion con stopwords (stopwords vienen sin acentos en NLTK?)
    text_norm = strip_accents(text)
    # permitimos letras a-z y letras acentuadas originales removidas por strip_accents, pero ya normalizamos
    tokens = re.findall(r"[a-z]+", text_norm)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    cleaned = " ".join(tokens)
    return cleaned, tokens

# UI
st.title("Análisis de reseñas")

col1, col2 = st.columns([1, 1])

with col1:
    st.header("Cargar datos")
    uploaded = st.file_uploader("Sube un CSV con una columna de texto (ej: reviews)", type=["csv"])
    st.markdown("O usa la muestra de prueba proporcionada (20 reseñas).")
    if "use_sample" not in st.session_state:
        st.session_state.use_sample = False
    if st.button("Usar muestra (20 reseñas)"):
        st.session_state.use_sample = True

with col2:
    st.header("Configuración")
    text_column = st.text_input("Nombre de la columna con texto (vacío = primera columna)", "")
    min_word_freq = st.slider("Frecuencia mínima para mostrar en top", 1, 5, 1)
    model_choice = st.selectbox("Modelo HF para sentimiento (multilingüe recomendado)",
                                options=["nlptown/bert-base-multilingual-uncased-sentiment",
                                         "distilbert-base-uncased-finetuned-sst-2-english (solo EN)"],
                                index=0)

# Cargar datos
if uploaded is not None:
    df = pd.read_csv(uploaded, sep=None, engine='python')
elif st.session_state.use_sample:
    sample = [
        "Me encantó el producto, funciona perfectamente y llegó rápido.",
        "Muy mala atención, no lo recomendaría.",
        "Calidad aceptable por el precio.",
        "No cumple lo prometido, decepcionado.",
        "Excelente, superó mis expectativas.",
        "Regular, tiene detalles a mejorar.",
        "Servicio al cliente increíble.",
        "Producto defectuoso, solicité devolución.",
        "Buen empaque y entrega puntual.",
        "No volvería a comprarlo.",
        "Súper práctico y económico.",
        "La descripción no coincide con el producto.",
        "Fácil de usar y buen soporte técnico.",
        "Demora en la entrega, pero funciona bien.",
        "Materiales de baja calidad.",
        "Recomendado, buen desempeño.",
        "Vino incompleto, faltaron piezas.",
        "Muy satisfecho con la compra.",
        "El color es diferente al mostrado.",
        "Buen precio, cumple su función."
    ]
    df = pd.DataFrame({"review": sample})
else:
    st.info("Sube un CSV o pulsa 'Usar muestra' para continuar.")
    st.stop()

# Determinar columna de texto
if text_column.strip() == "":
    text_col = df.columns[0]
else:
    text_col = text_column
if text_col not in df.columns:
    st.error(f"La columna '{text_col}' no existe en el CSV.")
    st.stop()

# Preprocesar
st.header("Preprocesamiento y visualizaciones")
df["_cleaned_text"] = ""
df["_tokens"] = df[text_col].astype(str).apply(lambda t: preprocess_text(t)[1])
df["_cleaned_text"] = df["_tokens"].apply(lambda toks: " ".join(toks))

all_tokens = [t for toks in df["_tokens"] for t in toks]
counter = Counter(all_tokens)
top10 = counter.most_common(10)

# Nube de palabras
if all_tokens:
    wc = WordCloud(width=800, height=400, background_color="white").generate(" ".join(all_tokens))
    fig1, ax1 = plt.subplots(figsize=(8, 4))
    ax1.imshow(wc, interpolation="bilinear")
    ax1.axis("off")
    st.subheader("Nube de palabras")
    st.pyplot(fig1)
else:
    st.write("No hay tokens para generar la nube.")

# Barra top N
topN = [p for p in counter.most_common(10) if p[1] >= min_word_freq]
if not topN:
    st.write("No hay palabras con la frecuencia mínima seleccionada.")
else:
    words, freqs = zip(*topN)
    fig2, ax2 = plt.subplots()
    ax2.barh(words[::-1], freqs[::-1])
    ax2.set_xlabel("Frecuencia")
    ax2.set_title("Top palabras")
    st.subheader("Top palabras (barra)")
    st.pyplot(fig2)

# --- Clasificación de sentimientos con HuggingFace (multilingüe recomendado) ---
st.header("Clasificación de sentimientos (modelo preentrenado)")

from transformers import pipeline

try:
    if "nlptown" in model_choice:
        # nlptown -> devuelve "1 star", "2 star" ... "5 stars"
        sentiment_pipe = pipeline("sentiment-analysis", model="nlptown/bert-base-multilingual-uncased-sentiment")
        chosen_model = "nlptown"
    else:
        # default English model
        sentiment_pipe = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
        chosen_model = "english"
except Exception as e:
    st.error("No se pudo cargar el modelo de transformers. Asegúrate de tener internet y transformers/torch instalados.")
    st.stop()

def map_nlptown_label(label_text):
    # label_text ejemplo: "1 star" o "5 stars"
    m = re.search(r"(\d)", label_text)
    if not m:
        return "NEUTRAL", 0.0
    val = int(m.group(1))
    if val <= 2:
        return "NEGATIVE", float((3 - val) / 3)  # score heurístico
    elif val == 3:
        return "NEUTRAL", 0.5
    else:
        return "POSITIVE", float((val - 3) / 2)

def classify_batch(texts):
    results = sentiment_pipe(list(texts))
    labels = []
    scores = []
    for r in results:
        lab = r.get("label", "")
        score = r.get("score", 0.0)
        if chosen_model == "nlptown":
            mapped_label, mapped_score = map_nlptown_label(lab)
            labels.append(mapped_label)
            scores.append(mapped_score if mapped_score is not None else score)
        else:
            # modelo en inglés ya devuelve POSITIVE/NEGATIVE
            labels.append(lab)
            scores.append(score)
    return labels, scores

labels, scores = classify_batch(df[text_col].astype(str).tolist())
df["sentiment_label"] = labels
df["sentiment_score"] = scores

st.subheader("Resultados por opinión")
st.dataframe(df[[text_col, "sentiment_label", "sentiment_score"]].reset_index(drop=True))

# Porcentaje por clase
dist = df["sentiment_label"].value_counts(normalize=True) * 100
fig3, ax3 = plt.subplots()
ax3.pie(dist.values, labels=dist.index, autopct="%1.1f%%", startangle=90)
ax3.axis("equal")
st.subheader("Porcentaje de opiniones por clase")
st.pyplot(fig3)

# Campo de texto para clasificar nuevo comentario usando st.form (evita reruns inesperados)
st.header("Clasificar un comentario nuevo")
with st.form(key="new_comment_form"):
    new_text = st.text_area("Escribe aquí tu comentario")
    submit = st.form_submit_button("Clasificar comentario")

if submit:
    if not new_text.strip():
        st.warning("Escribe un comentario para clasificar.")
    else:
        lab, sc = classify_batch([new_text])
        st.write(f"Sentimiento: **{lab[0]}** — confianza aproximada: {sc[0]:.3f}")
        if lab[0].lower().startswith("neg"):
            st.info("Tipo de comentario: Negativo — sugerir acción de mejora.")
        elif lab[0].lower().startswith("pos"):
            st.info("Tipo de comentario: Positivo — agradecer / potenciar.")
        else:
            st.info("Tipo de comentario: Neutral — evaluar para más contexto.")
