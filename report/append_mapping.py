"""Append the Capstone Portal SDG/WP mapping printout (A4) to the report, scaled onto Letter pages."""
import sys, pypdf
from pypdf import Transformation
src, att, out = sys.argv[1:4]
w = pypdf.PdfWriter(clone_from=src)
W, H = 612, 792
for p in pypdf.PdfReader(att).pages:
    pw, ph = float(p.mediabox.width), float(p.mediabox.height); k = min(W/pw, H/ph)
    w.add_blank_page(W, H).merge_transformed_page(p, Transformation().scale(k).translate((W-pw*k)/2, (H-ph*k)/2))
w.write(out)
