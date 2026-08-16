.PHONY: install data demo app test eval lint clean

install:
	pip install -r requirements.txt

data:
	python scripts/make_synthetic.py

demo: data
	python -m engine.pipeline data/demo_public/synthetic_gauge.png --out annotated.png

app: data
	python app.py

test: data
	pytest -q

eval:
	python -m scripts.eval_synthetic --n 200

clean:
	rm -f annotated.png audit.log
	rm -rf data/demo_public/synthetic_gauge.png data/demo_public/calibration.json
