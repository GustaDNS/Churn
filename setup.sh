#!/bin/bash

# Nome do projeto
PROJECT_NAME="churn_prediction_project"

echo "🚀 Iniciando a configuração do projeto: $PROJECT_NAME"

# 1. Criar estrutura de diretórios organizada
echo "📂 Criando estrutura de pastas..."
mkdir -p $PROJECT_NAME/src/{data,features,models,visualization}
mkdir -p $PROJECT_NAME/models
mkdir -p $PROJECT_NAME/webapp
mkdir -p $PROJECT_NAME/tests

# 2. Criar arquivos base
touch $PROJECT_NAME/README.md
touch $PROJECT_NAME/src/__init__.py
touch $PROJECT_NAME/.gitignore

# Criar um .gitignore padrão para Python
cat <<EOF > $PROJECT_NAME/.gitignore
# Byte-compiled / optimized / DLL files
__pycache__/
*.py[cod]
*$py.class
*.ipynb_checkpoints/

# Virtual Environments
venv/
env/
.env

# Data artifacts
data/
models/*.pkl
EOF

# 3. Criar requirements.txt com as bibliotecas essenciais
echo "📝 Criando requirements.txt..."
cat <<EOF > $PROJECT_NAME/requirements.txt
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
imbalanced-learn
streamlit
joblib
jupyter
EOF

# 4. Configurar Ambiente Virtual (Python)
echo "🐍 Configurando ambiente virtual (venv)..."
cd $PROJECT_NAME
python3 -m venv venv

# Ativar ambiente (detectando OS)
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
    source venv/Scripts/activate
else
    source venv/bin/activate
fi

# 5. Instalar dependências
echo "⬇️  Instalando dependências (isso pode demorar um pouco)..."
pip install --upgrade pip
pip install -r requirements.txt

echo "--------------------------------------------------------"
echo "✅ Projeto $PROJECT_NAME criado com sucesso!"
echo "--------------------------------------------------------"
echo "Para começar a trabalhar, execute:"
echo "  cd $PROJECT_NAME"
echo "  source venv/bin/activate  # (ou venv/Scripts/activate no Windows)"
echo "  jupyter notebook"
echo "--------------------------------------------------------"