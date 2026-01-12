import streamlit as st
import pandas as pd
import joblib
import sys
from pathlib import Path

# --- CONFIGURAÇÃO DE CAMINHOS (CRÍTICO) ---
# 1. Descobre a raiz do projeto (webapp -> raiz)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 2. Adiciona a raiz ao Python Path
# Isso é OBRIGATÓRIO para o joblib conseguir carregar classes do 'src'
sys.path.append(str(PROJECT_ROOT))

# 3. Define onde está o modelo
MODEL_PATH = PROJECT_ROOT / "models" / "churn_pipeline.pkl"

# --- FIM DA CONFIGURAÇÃO ---

st.set_page_config(
    page_title="Churn Predictor Pro",
    page_icon="📉",
    layout="centered"
)

@st.cache_resource
def load_model():
    """Carrega o modelo de forma segura."""
    if not MODEL_PATH.exists():
        return None
    
    try:
        # Carrega o pipeline completo
        model = joblib.load(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Erro ao ler o arquivo: {e}")
        return None

# Tenta carregar o modelo
pipeline = load_model()

# Header
st.title("📉 Customer Churn Prediction")
st.markdown("Enter customer details below to predict the probability of churn (cancellation).")

# Verificação de segurança na interface
if pipeline is None:
    st.error("🚨 ERRO CRÍTICO: Modelo não encontrado!")
    st.code(f"O App esperava o arquivo em:\n{MODEL_PATH}")
    st.warning("Solução: Pare o app e rode 'make train' no terminal.")
    st.stop() # Para a execução aqui se não tiver modelo

# --- User Inputs ---
st.sidebar.header("Customer Profile")

def user_input_features():
    # Inputs ajustados para bater com o que o modelo espera
    gender = st.sidebar.selectbox("Gender", ("Male", "Female"))
    contract = st.sidebar.selectbox("Contract Type", ("Month-to-month", "One year", "Two year"))
    senior_citizen = st.sidebar.checkbox("Is Senior Citizen?", value=False)
    
    tenure = st.sidebar.slider("Tenure (Months)", 1, 72, 12)
    monthly_charges = st.sidebar.number_input("Monthly Charges ($)", 18.0, 120.0, 65.0)
    total_charges = st.sidebar.number_input("Total Charges ($)", 18.0, 8000.0, 500.0)

    # DataFrame com as colunas EXATAS do treino
    data = {
        'Contract': contract,
        'Tenure': tenure,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges,
        'gender': gender,
        'SeniorCitizen': 1 if senior_citizen else 0
    }
    
    return pd.DataFrame([data])

input_df = user_input_features()

# Display User Input
st.subheader("Customer Data Summary")
st.dataframe(input_df)

# --- Prediction Logic ---
if st.button("Predict Churn Risk", type="primary"):
    # O pipeline já cuida do OneHotEncoding e Scaling automaticamente
    prediction = pipeline.predict(input_df)[0]
    probability = pipeline.predict_proba(input_df)[0][1]

    st.markdown("---")
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"🚨 **High Risk of Churn**")
        st.metric(label="Churn Probability", value=f"{probability:.2%}", delta="High Risk")
        st.warning("Recommendation: Offer a discount or long-term contract incentive immediately.")
    else:
        st.success(f"✅ **Low Risk of Churn**")
        st.metric(label="Churn Probability", value=f"{probability:.2%}", delta="-Low Risk")