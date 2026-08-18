.PHONY: help install data baseline train evaluate roi test demo all clean
PY ?= python3
export PYTHONPATH := src

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## install dependencies
	$(PY) -m pip install -r requirements.txt

data:  ## download CUAD and build the clause-level splits
	$(PY) -m contract_risk.cli prepare-data --plot

baseline:  ## majority + TF-IDF/LogReg control group
	$(PY) -m contract_risk.cli baseline

train:  ## LoRA fine-tune (needs a GPU to be quick)
	$(PY) -m contract_risk.cli train

evaluate:  ## tune thresholds on validation, report on test
	$(PY) -m contract_risk.cli evaluate

roi:  ## business case with sensitivity analysis
	$(PY) -m contract_risk.cli roi

test:  ## run the test suite
	$(PY) -m pytest -q

demo:  ## launch the Gradio app
	$(PY) app/app.py

all: data baseline train evaluate roi  ## the full pipeline in order

clean:  ## remove generated artifacts (keeps the trained adapter)
	rm -rf checkpoints results/*.png results/*.json results/*.md data/processed/*.parquet
