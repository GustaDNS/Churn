# Makefile ajustado para Windows

# Detecta o sistema operacional para definir o comando Python correto
ifeq ($(OS),Windows_NT)
    PYTHON = python
    RM_CMD = del /Q /S
    RM_DIR = rmdir /S /Q
    FIX_PATH = $(subst /,\,$1)
else
    PYTHON = python3
    RM_CMD = rm -rf
    RM_DIR = rm -rf
    FIX_PATH = $1
endif

.PHONY: data train test run clean

data:
	@echo "🔄 Generating synthetic data..."
	$(PYTHON) churn_prediction_project/src/data/make_dataset.py

train:
	@echo "🧠 Training model..."
	$(PYTHON) churn_prediction_project/src/models/train_model.py

test:
	@echo "🧪 Running unit tests..."
	pytest churn_prediction_project/tests/test_model.py

viz:
	@echo "🎨 Generating plots..."
	$(PYTHON) churn_prediction_project/src/visualization/visualize.py

run:
	@echo "🚀 Launching Streamlit App..."
	streamlit run churn_prediction_project/webapp/app.py

clean:
	@echo "🧹 Cleaning up..."
	-$(RM_CMD) *.pyc
	-$(RM_DIR) __pycache__
	-$(RM_CMD) churn_prediction_project/models\*.pkl