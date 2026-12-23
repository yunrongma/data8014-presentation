#!/usr/bin/env python3
"""Regenerate the vector PDFs with a local TeX installation; normal report builds use the included PDFs."""
from pathlib import Path
import subprocess,shutil
root=Path(__file__).resolve().parents[1]
build=root/'.figure_build';build.mkdir(exist_ok=True)
for p in sorted((root/'figures').glob('*.tex')):
 run=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','-output-directory='+str(build),str(p)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 if run.returncode:raise SystemExit(run.stdout)
 shutil.copyfile(build/(p.stem+'.pdf'),root/'figures'/(p.stem+'.pdf'))
 print('Built',p.stem+'.pdf')

