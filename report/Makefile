# Build the report: pdflatex -> make_refs.py (numbers references in order of citation) -> pdflatex x2
main.pdf: *.tex refs.bib make_refs.py
	test -f refs_table.tex || echo "" > refs_table.tex
	pdflatex -interaction=nonstopmode main.tex
	python3 make_refs.py
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex
clean:
	rm -f *.aux *.log *.toc *.lof *.lot *.out *.bbl *.blg
