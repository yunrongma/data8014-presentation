all:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

assets:
	python3 scripts/build_assets.py
	python3 scripts/compile_figures.py

clean:
	latexmk -c main.tex

