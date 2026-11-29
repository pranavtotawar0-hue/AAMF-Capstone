# Changes made to the supplied template (`Capstone File.tex`)

The report keeps the template's chapter structure and preliminary pages and adjusts formatting to the **TIET Report Format Guidelines**. Every change is listed below.

| Area | Template | This report | Why |
|---|---|---|---|
| Paper / margins | as supplied | A4 portrait; top/bottom/right 1", left 1.5" (`geometry`) | Guideline |
| Font | Computer Modern | Times (`mathptmx`), text and maths | Guideline: Times New Roman |
| Chapter names | template default size | 16 pt bold, upper case (`titlesec`) | Guideline |
| Section headings | default | 14 pt bold; subsections 12 pt bold | Guideline |
| Body text | 12 pt | 12 pt, 1.5 line spacing (`setspace`) | Guideline |
| Tables and captions | default | 10 pt (`\footnotesize` at 12 pt), via `caption` and `etoolbox` | Guideline |
| Page numbers | header/varied | bottom centre on every page, chapter openers included (`fancyhdr`) | Guideline |
| References | — | IEEE numeric, order of appearance (`ieeetr.bst`; `IEEEtran.bst` was not installed and gives the same ordering) | Guideline |
| Source files | one `.tex` | `main.tex` + `front.tex`, `ch1–ch7.tex`, `appB.tex`, `refs.bib` | Maintainability; same content order |
| Placeholders | — | `\PH{…}` macro prints red text | Missing information is visible, never invented |
| Table columns | — | ragged-right paragraph columns (`P{}`/`Y`) | Avoid justified gaps in narrow cells |
| Appendix A | — | generated from `refs.bib` (title "APPENDIX A: REFERENCES") | Guideline |
| Appendix B | — | plagiarism-report placeholder page | Report must come from the university tool |

Every figure and table has a caption and is referenced in the text.

**Build:** `cd report && pdflatex main && bibtex main && pdflatex main && pdflatex main` (or `latexmk -pdf main.tex`). The build finishes with no errors and no undefined references; one table has a cosmetic 11 pt overfull line.
