import sys
import os
from pathlib import Path
import pytest
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# --- CORREÇÃO DE CAMINHO ---
# Adiciona a raiz do projeto ao Python Path forçadamente
# tests -> churn_prediction_project (Raiz)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))
# --------------------------------------

# Agora importamos da pasta correta (src.features, não mais src.models)
from src.features.build_features import get_processing_pipeline

@pytest.fixture
def sample_data():
    """Cria um dataframe falso para testes."""
    df = pd.DataFrame({
        'Tenure': [1, 12, 24, 5],
        'MonthlyCharges': [50.0, 70.0, 80.0, 20.0],
        'TotalCharges': [50.0, 840.0, 1920.0, 100.0],
        'SeniorCitizen': [0, 1, 0, 0],
        'Contract': ['Month-to-month', 'One year', 'Two year', 'Month-to-month'],
        'gender': ['Male', 'Female', 'Male', 'Female'],
        'Churn': [1, 0, 0, 1]
    })
    return df

def test_pipeline_construction():
    """Testa se o pipeline é construído corretamente."""
    num_feats = ['Tenure']
    cat_feats = ['Contract']
    
    # Chama a função que criamos no build_features.py
    pipeline = get_processing_pipeline(num_feats, cat_feats)
    
    # O retorno deve ser um ColumnTransformer
    assert isinstance(pipeline, ColumnTransformer)

def test_pipeline_transformation(sample_data):
    """Testa se o pipeline consegue processar dados sem quebrar."""
    num_feats = ['Tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
    cat_feats = ['Contract', 'gender']
    
    pipeline = get_processing_pipeline(num_feats, cat_feats)
    
    # Remove a coluna alvo para simular dados reais
    X = sample_data.drop('Churn', axis=1)
    
    # Tenta transformar os dados (fit_transform)
    # Se houver erro de lógica, vai quebrar aqui
    X_processed = pipeline.fit_transform(X)
    
    # Verifica se gerou uma matriz (numpy array ou similar)
    assert X_processed is not None
    # Verifica se o número de linhas manteve-se igual
    assert X_processed.shape[0] == len(X)

def test_missing_values_handling():
    """Testa se o pipeline lida com valores nulos (NaN) automaticamente."""
    df_missing = pd.DataFrame({
        'Tenure': [np.nan, 12],
        'MonthlyCharges': [50.0, np.nan],
        'TotalCharges': [50.0, 100.0],
        'SeniorCitizen': [0, 1],
        'Contract': ['Month-to-month', np.nan], # Categoria faltando
        'gender': ['Male', 'Female']
    })
    
    num_feats = ['Tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
    cat_feats = ['Contract', 'gender']
    
    pipeline = get_processing_pipeline(num_feats, cat_feats)
    
    try:
        X_processed = pipeline.fit_transform(df_missing)
        assert X_processed.shape[0] == 2
    except ValueError as e:
        pytest.fail(f"O Pipeline quebrou com dados nulos: {e}")