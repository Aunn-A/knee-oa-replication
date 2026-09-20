# Reproduction targets. See README.md for the full run order and prerequisites.
# Everything runs from the repository root with the project virtualenv.
PY := .venv/bin/python
RAW := data/raw/KneeXrayData.zip

.PHONY: help setup data checkpoints test analysis report train clean-interim

help:
	@echo "setup        create .venv and install pinned requirements"
	@echo "data         inventory, manifests, split audit, extract kneeKL224 (needs $(RAW))"
	@echo "checkpoints  convert the two shipped .pth checkpoints to state_dicts (needs $(RAW))"
	@echo "test         run the test suite (58 tests, ~8 min)"
	@echo "analysis     rebuild every analysis table from committed predictions (no archive, no GPU)"
	@echo "report       analysis + the paper comparison table"
	@echo "train        one run: make train MATRIX=wm04 SEED=0   (~2.5 h on MPS; MATRIX=ce for cross-entropy)"

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

data: $(RAW)
	$(PY) -m src.data.inventory
	$(PY) -m src.data.build_manifests
	$(PY) -m src.data.verify_splits
	$(PY) -m src.data.extract_kneekl224
	$(PY) -m src.data.audit_checkpoints              # reads the shipped .pth filenames from the archive

checkpoints: $(RAW)
	$(PY) -m src.eval.load_shipped_checkpoint \
	  --member "KneeXrayData/ClsKLData/models/model_best/vgg19/vgg-19-SGD-1/9-0.677-0.696-0.475.pth" \
	  --out_dir outputs/runs/shipped_vgg19_wloss1
	$(PY) -m src.eval.load_shipped_checkpoint \
	  --member "KneeXrayData/ClsKLData/models/model_best/vgg19/vgg-19-SGD-0/6-0.674-0.693-0.497.pth" \
	  --out_dir outputs/runs/shipped_vgg19_wloss0

test:
	$(PY) -m pytest -q

# Rebuilds from the committed predictions_*.csv files: needs neither the archive nor a GPU.
analysis:
	$(PY) -m src.eval.sign_test
	$(PY) -m src.eval.error_structure
	$(PY) -m src.eval.error_split
	$(PY) -m src.eval.auto_test_gap
	$(PY) -m src.eval.calibration
	$(PY) -m src.eval.power_analysis                       # assumed sigma, as used for ANALYSIS_PLAN amendment 1
	$(PY) -m src.eval.power_analysis --sigma 0.0066 --delta 0.0119 \
	  --out outputs/tables/T2_power_analysis_measured.csv  # measured sigma for the two ordinal arms (F4)

report: analysis
	$(PY) -m src.report.compare_to_paper
	$(PY) -m src.report.make_figures        # Fig 6 needs data/interim (make data); others need only predictions

train:
	@test -n "$(MATRIX)" -a -n "$(SEED)" || (echo "usage: make train MATRIX={wm04|wm02|ce} SEED={0|1|2}"; exit 1)
	./scripts_run_seed.sh $(MATRIX) $(SEED)

clean-interim:
	rm -rf data/interim/kneeKL224

$(RAW):
	@echo "Missing $(RAW). Download it first (7.17 GB):"
	@echo "  curl -L -o $(RAW) 'https://data.mendeley.com/public-files/datasets/56rmx5bjcr/files/205a9a5d-5de5-4f06-8f63-e430ed23ca44/file_downloaded'"
	@echo "  shasum -a 256 $(RAW)   # expect 3b4b93b3a3e2e2f059684f5d2b8bbd05aa7776d0199365fc6db51b93dc667505"
	@exit 1
