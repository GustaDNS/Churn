import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import sys

# Adiciona o diretório raiz ao path para conseguir ler configs se necessário
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

def plot_correlation(input_path, output_path):
    """Gera uma matriz de correlação e salva como PNG."""
    
    if not os.path.exists(input_path):
        print(f"Arquivo {input_path} não encontrado. Rode 'make data' primeiro.")
        return

    df = pd.read_csv(input_path)
    
    # Filtrar apenas colunas numéricas para correlação
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Matriz de Correlação - Telecom Churn")
    
    # Garante que a pasta de output existe
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    plt.savefig(output_path)
    print(f"📊 Gráfico salvo em: {output_path}")

if __name__ == "__main__":
    # Caminhos fixos
    INPUT = "data/raw/telecom_churn.csv"
    OUTPUT = "reports/figures/correlation_matrix.png"
    
    plot_correlation(INPUT, OUTPUT)