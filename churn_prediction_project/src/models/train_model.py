import pandas as pd
import yaml
import joblib
import logging
import sys
import json
import os
from pathlib import Path

# --- A CORREÇÃO MÁGICA COMEÇA AQUI ---
# 1. Descobre onde é a raiz do projeto
# models -> src -> churn_prediction_project (Raiz)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 2. Adiciona a raiz ao caminho de busca do Python
# Isso ensina o Python a encontrar a pasta "src"
sys.path.append(str(PROJECT_ROOT))
# --------------------------------------

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, f1_score
from sklearn.pipeline import Pipeline

# Agora o import vai funcionar porque o sys.path já conhece a raiz
from src.features.build_features import get_processing_pipeline

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def load_params():
    """Carrega params.yaml usando caminho absoluto."""
    params_path = PROJECT_ROOT / "params.yaml"
    try:
        with open(params_path, "r") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        logger.error(f"❌ Não achei o arquivo em: {params_path}")
        sys.exit(1)

def main():
    params = load_params()
    
    # Caminhos Absolutos
    raw_path = PROJECT_ROOT / params['data']['raw_path']
    model_path = PROJECT_ROOT / params['model']['model_path']
    metrics_path = PROJECT_ROOT / params['reports']['metrics_file']

    # 1. Load Data
    if not raw_path.exists():
        logger.error(f"❌ Arquivo de dados não encontrado em: {raw_path}")
        logger.error("Dica: Rode 'make data' primeiro.")
        return
    
    df = pd.read_csv(raw_path)
    
    # 2. Configurar Variáveis
    target = 'Churn'
    features = ['Contract', 'Tenure', 'MonthlyCharges', 'TotalCharges', 'gender', 'SeniorCitizen']
    num_feats = ['Tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
    cat_feats = ['Contract', 'gender']

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=params['data']['test_size'], random_state=params['base']['random_state']
    )

    # 3. Pipeline e Treino
    logger.info("🧠 Treinando modelo...")
    processing = get_processing_pipeline(num_feats, cat_feats)
    
    # Monta o Pipeline Final
    full_pipeline = Pipeline(steps=[
        ('preprocessor', processing),
        ('classifier', RandomForestClassifier(n_estimators=params['model']['n_estimators'], random_state=42))
    ])
    
    full_pipeline.fit(X_train, y_train)

    # 4. Salvar Métricas
    y_pred = full_pipeline.predict(X_test)
    metrics = {
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred)
    }
    
    # Cria a pasta reports se não existir
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    # 5. Salvar Modelo
    # Cria a pasta models se não existir
    model_path.parent.mkdir(parents=True, exist_ok=True)
    
    joblib.dump(full_pipeline, model_path)
    logger.info(f"💾 Modelo salvo corretamente em: {model_path}")

if __name__ == "__main__":
    main()