install:
	pip install -e .

lint:
	ruff han

test:
	pytest -q

run-demo:
	python experiments/run_experiment.py --config configs/env.yaml

show-logs:
	python experiments/plot_traces.py

show-logs-compact:
	python experiments/plot_traces.py --compact
