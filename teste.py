import pandas as pd
import streamlit as st
from datetime import datetime, date, time

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Monitoramento Emocional Diário", layout="wide")

ARQUIVO = "dados_emocionais.csv"

COLUNAS = [
    "data","hora_dormir","hora_acordar","horas_sono",
    "bem","felicidade","energia",
    "estresse","irritabilidade","ansiedade",
    "medicacoes","nao_tomou",
    "score","estado"
]

# -----------------------
# FUNÇÕES
# -----------------------

def carregar():
    try:
        df = pd.read_csv(ARQUIVO)
        df["data"] = pd.to_datetime(df["data"], dayfirst=True).dt.date
    except:
        df = pd.DataFrame(columns=COLUNAS)
    return df

def salvar(df):
    df_copy = df.copy()
    df_copy["data"] = pd.to_datetime(df_copy["data"]).dt.strftime("%d/%m/%Y")
    df_copy.to_csv(ARQUIVO, index=False)

def calcular_sono(dormir, acordar):
    inicio = datetime.combine(date.today(), dormir)
    fim = datetime.combine(date.today(), acordar)

    if fim < inicio:
        fim = fim.replace(day=fim.day + 1)

    return round((fim - inicio).total_seconds() / 3600, 2)

def analisar_sono(horas):
    if horas < 5:
        return 2, "Sono ruim"
    elif horas < 7:
        return 5, "Sono médio"
    elif horas <= 9:
        return 9, "Sono ideal"
    else:
        return 4, "Sono em excesso"

def ajustar_energia(energia, horas_sono):
    if energia > 7 and horas_sono < 6:
        return energia - 4
    if energia < 4:
        return energia - 2
    return energia

def calcular_score(bem, felicidade, energia, sono,
                   estresse, ansiedade, irritabilidade,
                   horas_sono):

    energia_corrigida = ajustar_energia(energia, horas_sono)

    positivo = (bem + felicidade + energia_corrigida + sono) / 4
    negativo = (estresse + ansiedade + irritabilidade) / 3

    return round(positivo - negativo, 2)

def analisar_estado(bem, energia, felicidade,
                   ansiedade, irritabilidade, estresse,
                   horas_sono, nao_tomou):

    risco = 0

    if horas_sono < 5:
        risco += 3
    elif horas_sono < 7:
        risco += 2
    elif horas_sono > 9:
        risco += 2

    if energia > 7:
        risco += 2
    elif energia < 4:
        risco += 2

    if ansiedade > 6:
        risco += 2
    if estresse > 6:
        risco += 2
    if irritabilidade > 6:
        risco += 2

    if nao_tomou:
        risco += 2

    if energia > 7 and horas_sono < 6:
        return "Alerta (alta energia + pouco sono)"

    if energia < 4 and horas_sono > 8:
        return "Baixo (possível queda)"

    if ansiedade > 6 and horas_sono < 6:
        return "Ansioso"

    if energia > 7 and irritabilidade > 6:
        return "Agitado"

    if risco >= 7:
        return "Crítico"
    if risco >= 5:
        return "Alerta"
    if risco >= 3:
        return "Atenção"

    if felicidade > 7 and energia > 6 and risco < 3:
        return "Positivo"

    return "Estável"

# -----------------------
# MACHINE LEARNING
# -----------------------

def treinar_modelo(df):
    if len(df) < 10:
        return None

    df_ml = df.copy()
    df_ml["estado"] = df_ml["estado"].astype("category").cat.codes

    X = df_ml[[
        "bem","felicidade","energia",
        "estresse","irritabilidade","ansiedade",
        "horas_sono"
    ]]

    y = df_ml["estado"]

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    modelo = RandomForestClassifier(n_estimators=100)
    modelo.fit(X_train, y_train)

    return modelo, df_ml["estado"].astype("category").cat.categories

def prever(modelo, categorias, dados):
    if modelo is None:
        return "Poucos dados"
    pred = modelo.predict([dados])[0]
    return categorias[pred]

# -----------------------
# APP
# -----------------------

st.title("Monitoramento Emocional Diário")
st.caption("Preencha no final do dia.")

df = carregar()

st.markdown("### Data")
data_registro = st.date_input("", date.today(), format="DD/MM/YYYY")

with st.form("registro"):

    col1, col2 = st.columns(2)

    with col1:
        bem = st.radio("Bem", list(range(1, 11)), index=4, horizontal=True)
        energia = st.radio("Energia", list(range(1, 11)), index=4, horizontal=True)

    with col2:
        felicidade = st.radio("Felicidade", list(range(1, 11)), index=4, horizontal=True)
        estresse = st.radio("Estresse", list(range(1, 11)), index=4, horizontal=True)

    col3, col4 = st.columns(2)

    with col3:
        ansiedade = st.radio("Ansiedade", list(range(1, 11)), index=4, horizontal=True)

    with col4:
        irritabilidade = st.radio("Irritabilidade", list(range(1, 11)), index=4, horizontal=True)

    st.markdown("### Sono e medicação")

    c1, c2 = st.columns(2)

    with c1:
        hora_dormir = st.time_input("Dormiu às", time(23,0))

    with c2:
        hora_acordar = st.time_input("Acordou às", time(7,0))

    medicacoes = st.text_input("Medicações")
    nao_tomou = st.text_input("Quais NÃO tomou?")

    enviar = st.form_submit_button("Salvar")

# SALVAR
if enviar:

    horas_sono = calcular_sono(hora_dormir, hora_acordar)
    sono_score, _ = analisar_sono(horas_sono)

    score = calcular_score(
        bem, felicidade, energia,
        sono_score, estresse, ansiedade, irritabilidade,
        horas_sono
    )

    estado = analisar_estado(
        bem, energia, felicidade,
        ansiedade, irritabilidade, estresse,
        horas_sono, nao_tomou
    )

    novo = pd.DataFrame([{
        "data": data_registro,
        "hora_dormir": hora_dormir,
        "hora_acordar": hora_acordar,
        "horas_sono": horas_sono,
        "bem": bem,
        "felicidade": felicidade,
        "energia": energia,
        "estresse": estresse,
        "irritabilidade": irritabilidade,
        "ansiedade": ansiedade,
        "medicacoes": medicacoes,
        "nao_tomou": nao_tomou,
        "score": score,
        "estado": estado
    }])

    df = df[df["data"] != data_registro]
    df = pd.concat([df, novo], ignore_index=True)

    salvar(df)
    st.success(f"Estado: {estado}")

# DASHBOARD
if not df.empty:

    ultimo = df.iloc[-1]

    st.subheader("Resumo")

    k1, k2, k3, k4 = st.columns(4)

    k1.metric("Sono", ultimo["horas_sono"])
    k2.metric("Score", ultimo["score"])
    k3.metric("Estado", ultimo["estado"])

    modelo_info = treinar_modelo(df)

    if modelo_info:
        modelo, categorias = modelo_info

        dados = [
            ultimo["bem"], ultimo["felicidade"], ultimo["energia"],
            ultimo["estresse"], ultimo["irritabilidade"],
            ultimo["ansiedade"], ultimo["horas_sono"]
        ]

        previsao = prever(modelo, categorias, dados)
        k4.metric("Previsão", previsao)
    else:
        k4.metric("Previsão", "Poucos dados")

    # 📊 GRÁFICO 1 - SCORE
    st.subheader("Evolução do Score")
    st.line_chart(df.set_index("data")[["score"]])

    # 📊 GRÁFICO 2 - SONO vs SCORE
    st.subheader("Sono x Score")
    st.line_chart(df.set_index("data")[["horas_sono", "score"]])

    # HISTÓRICO
    st.subheader("Histórico")

    df_exibir = df.copy()
    df_exibir["data"] = pd.to_datetime(df_exibir["data"]).dt.strftime("%d/%m/%Y")

    st.dataframe(df_exibir)