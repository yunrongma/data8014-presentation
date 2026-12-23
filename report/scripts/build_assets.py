#!/usr/bin/env python3
"""Build report tables and vector plot sources from the supplied experiment summaries.
No training or new performance measurements are performed.
"""
from pathlib import Path
import argparse, csv, json, statistics, shutil, hashlib
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--project',type=Path);a=p.parse_args()
if a.project:
 src=a.project/'data_and_results'
 for name in ['summary.json','runs.csv','all_24_runs_summary.json','diagnostics_27_summary.json','primary_manifest.json','secondary_manifest.json','primary_audit.json','secondary_audit.json','case_studies.json','mechanisms/summary.json','mechanisms/runs.csv','mechanisms/masks.csv','transfer/summary.json','transfer/runs.csv','transfer/paired.csv']:
  dest=R/'evidence'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src/name,dest)
D=R/'evidence';T=R/'tables';F=R/'figures'
T.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
read=lambda n:json.loads((D/n).read_text())
base=read('summary.json');raw=list(csv.DictReader((D/'runs.csv').open()))
runs=read('all_24_runs_summary.json');diag=read('diagnostics_27_summary.json')
mech=read('mechanisms/summary.json');trans=read('transfer/summary.json')
checked_keys=set()
def g(split,mode,cond,setname,group):
 rows=[x for x in base['groups'] if (x['split'],x['mode'],x['condition'],x['set'],x['group'])==(split,mode,cond,setname,group)]
 assert len(rows)==1
 x=rows[0];rs=[r for r in raw if (r['split'],r['mode'],r['condition'],r['set'],r['group'])==(split,mode,cond,setname,group)]
 assert len(rs)==3 and {r['seed'] for r in rs}=={'11','22','33'}
 vals=[float(r['accuracy']) for r in rs]
 assert abs(statistics.mean(vals)-x['accuracy_mean'])<1e-12
 assert abs(statistics.stdev(vals)-x['accuracy_sd'])<1e-12
 checked_keys.add((split,mode,cond,setname,group))
 return x
pct=lambda v:f'{v*100:.2f}'
cell=lambda x:r'$'+pct(x['accuracy_mean'])+r'\pm'+pct(x['accuracy_sd'])+'$'
def write(n,s):(T/n).write_text(s+'\n')
order=[('primary','sample',c) for c in ['answer','filler','copy','trace']]+[('primary','compute',c) for c in ['answer','trace']]+[('secondary','compute',c) for c in ['answer','trace']]
rows=[]
for split,mode,c in order:
 label=('Primary' if split=='primary' else 'Secondary')+('/E' if mode=='sample' else '/C')
 vals=[g(split,mode,c,s,gr) for s,gr in [('id_test','all'),('combination','seen'),('combination','unseen'),('depth','all')]]
 rows.append(label+' & '+c.title()+' & '+' & '.join(cell(v) for v in vals)+r' \\')
write('base_rows.tex','\n'.join(rows))
strata=[]
for split,mode,c in order:
 dirs=['END-ROT','ROT-END'] if split=='primary' else ['PAIR-ROT','ROT-PAIR']
 vals=[g(split,mode,c,'combination',f'stratum/d{d}/{di}/unseen') for d in [3,4] for di in dirs]
 strata.append(('P' if split=='primary' else 'S')+('/E' if mode=='sample' else '/C')+' & '+c.title()+' & '+' & '.join(cell(v) for v in vals)+r' \\')
write('strata_rows.tex','\n'.join(strata))
res=[]
for split,mode,c in order:
 rr=[v for v in runs.values() if (v['split'],v['mode'],v['condition'])==(split,mode,c)]
 mean=lambda k:statistics.mean(v[k] for v in rr)
 res.append(('P' if split=='primary' else 'S')+('/E' if mode=='sample' else '/C')+' & '+c.title()+f" & {mean('updates'):,.0f} & {mean('examples'):,.0f} & {mean('flops')/1e12:,.2f} & {mean('training_seconds'):.1f} & {mean('peak_cuda_memory_bytes')/2**20:.1f}"+r' \\')
write('resource_rows.tex','\n'.join(res))
tr=[]
lookup=lambda mode,task,response:next(x for x in trans['means'] if (x['mode'],x['task'],x['response'])==(mode,task,response))
for task,response,label in [('answer','answer','Repeated Answer / direct'),('filler','answer','Filler / direct'),('step','answer','Isolated Step / direct'),('trace','answer','Trace / direct'),('trace','trace','Same Trace weights / trace')]:
 vals=[lookup(m,task,response) for m in ['sample','compute']]
 tr.append(label+' & '+' & '.join('$'+pct(v['unseen'])+r'\pm'+pct(v['unseen_sd'])+'$' for v in vals)+r' \\')
write('transfer_rows.tex','\n'.join(tr))
placement={x['condition']:x for x in mech['means'] if x['mode']=='sample'}
pr=[]
for pos,n in enumerate(mech['unseen_d4_pair_support'],1):
 cells=[]
 for j,c in enumerate(['early','middle','late'],1):
  s=pct(placement[c][f'pair{pos}'])
  cells.append(r'\textbf{'+s+'}' if j==pos else s)
 pr.append(f'{pos}--{pos+1} & {n} & '+' & '.join(cells)+r' \\')
write('placement_rows.tex','\n'.join(pr))
probe_rows=[];intervention_rows=[]
for split,mode in [('primary','sample'),('primary','compute'),('secondary','compute')]:
 for setn in ['combination','depth']:
  ds=[diag[f'{split}-{mode}-trace-s{s}'][setn] for s in [11,22,33]]
  vals=[statistics.mean(x['probes']['all'][k]['rate'] for x in ds) for k in ['single_operation','gold_prefix','generated_prefix']]
  n=sum(x['probes']['all']['generated_prefix']['eligible'] for x in ds)
  probe_rows.append(('P' if split=='primary' else 'S')+('/E' if mode=='sample' else '/C')+' & '+('Combination' if setn=='combination' else 'Depth 5--8')+' & '+' & '.join(pct(v) for v in vals)+f' & {n:,}/3,000'+r' \\')
 for seed in [11,22,33]:
  x=diag[f'{split}-{mode}-trace-s{seed}']['combination']
  cats=x['substitution_answer_categories'];intervention_rows.append(('P' if split=='primary' else 'S')+('/E' if mode=='sample' else '/C')+f' & {seed} & '+str(x['substitution']['eligible'])+' & '+pct(x['substitution']['rate'])+' & '+pct(x['sham']['rate'])+' & '+str(cats.get('alternate',0))+' & '+str(cats.get('retained_original',0))+' & '+str(cats.get('other_or_invalid',0))+' & '+str(x['repair_eligible_errors'])+r' \\')
write('probe_rows.tex','\n'.join(probe_rows));write('intervention_rows.tex','\n'.join(intervention_rows))
maskrows=[]
masklabels={'visible':'Full context','hide_input':'Hide input','hide_previous':'Hide previous string','hide_latest':'Hide latest state','latest_only':'Latest digits only','no_digits':'Hide all state/input digits'}
maskraw=list(csv.DictReader((D/'mechanisms/masks.csv').open()))
for mode in masklabels:
 rr=sorted([x for x in maskraw if x['mode']==mode],key=lambda x:int(x['seed']))
 mu=mech['mask_means'][mode]
 maskrows.append(masklabels[mode]+' & '+' & '.join(pct(float(x['correct'])) for x in rr)+' & '+pct(mu['correct'])+' & '+pct(mu['valid'])+r' \\')
write('mask_rows.tex','\n'.join(maskrows))
runrows=[]
for name,x in sorted(runs.items()):
 runrows.append(name.replace('primary','P').replace('secondary','S').replace('sample','E').replace('compute','C')+' & '+f"{x['training_seconds']:.1f}"+' & '+' & '.join(pct(x[k]) for k in ['id_test_acc','comb_seen_acc','comb_unseen_acc','depth_all_acc'])+r' \\')
write('run_rows.tex','\n'.join(runrows))
pairedrows=[]
for x in trans['contrasts']:
 pairedrows.append(('E' if x['mode']=='sample' else 'C')+' & '+x['comparison'].replace('trace-output','Trace output').replace('trace-direct','Trace direct').replace('filler-direct','Filler direct').replace('repeat-direct','Repeat direct').replace('step-direct','Step direct').replace('minus',r'$-$')+' & '+' & '.join(f"{x[k]:+.2f}" for k in ['s11','s22','s33','mean_pp','sd_pp'])+r' \\')
write('paired_transfer_rows.tex','\n'.join(pairedrows))
macros=[]
for table in sorted(T.glob('*_rows.tex')):
 name='Report'+''.join(v.title() for v in table.stem.split('_'))
 macros.append(chr(92)+'newcommand{'+chr(92)+name+'}{%\n'+table.read_text().rstrip()+'%\n}\n')
write('table_macros.tex','\n'.join(macros))
facts={}
def fact(k,v):
 facts[k]=v
fact('PrimaryAnswer',g('primary','sample','answer','combination','unseen')['accuracy_mean']*100)
fact('PrimaryFiller',g('primary','sample','filler','combination','unseen')['accuracy_mean']*100)
fact('PrimaryCopy',g('primary','sample','copy','combination','unseen')['accuracy_mean']*100)
fact('SecondaryAnswer',g('secondary','compute','answer','combination','unseen')['accuracy_mean']*100)
fact('SecondaryTrace',g('secondary','compute','trace','combination','unseen')['accuracy_mean']*100)
fact('PlacementAligned',statistics.mean(x['matched'] for x in mech['alignment'])*100)
fact('PlacementOther',statistics.mean(x['unmatched'] for x in mech['alignment'])*100)
fact('PlacementGap',statistics.mean(x['difference_pp'] for x in mech['alignment']))
fact('PlacementGapSD',statistics.stdev(x['difference_pp'] for x in mech['alignment']))
fact('SampleDirect',lookup('sample','trace','answer')['unseen']*100)
fact('SampleTrace',lookup('sample','trace','trace')['unseen']*100)
fact('ComputeDirect',lookup('compute','trace','answer')['unseen']*100)
fact('ComputeTrace',lookup('compute','trace','trace')['unseen']*100)
fact('GoldPrefixDepth',statistics.mean(diag[f'primary-sample-trace-s{s}']['depth']['probes']['all']['gold_prefix']['rate'] for s in [11,22,33])*100)
write('facts.tex','\n'.join(chr(92)+'newcommand{'+chr(92)+k+'}{'+f'{v:.2f}'+'}' for k,v in facts.items()))
# Vector PGFPlots sources. Coordinates and SDs are generated from the same verified groups.
PRE=r"""\documentclass[tikz,border=3pt]{standalone}
\usepackage{pgfplots,times}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18,every axis/.append style={font=\small,tick label style={font=\small},label style={font=\small},title style={font=\small},axis line style={gray!65},grid style={gray!18},ymajorgrids=true,axis on top,legend style={font=\footnotesize,draw=none}}}
\definecolor{ans}{HTML}{386A93}
\definecolor{tra}{HTML}{2D7955}
\definecolor{fil}{HTML}{9299A5}
\definecolor{cop}{HTML}{C88A46}
\begin{document}
"""
POST='\n\\end{document}\n'
def fig(name,body):(F/(name+'.tex')).write_text(PRE+body+POST)
pairs=[]
for c in ['answer','filler','copy','trace']:
 x=g('primary','sample',c,'combination','unseen');pairs.append((x['accuracy_mean']*100,x['accuracy_sd']*100))
body=r"""\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.05cm},width=7.0cm,height=5.15cm,ymin=0,ymax=115,ytick={0,25,50,75,100},ylabel={Strict accuracy (\%)}]
\nextgroupplot[title={(a) Primary: equal exposure},xtick={1,2,3,4},xticklabels={Answer,Filler,Copy,Trace},x tick label style={rotate=20,anchor=east},ybar,bar shift=0pt,bar width=15pt,xmin=.4,xmax=4.6]
"""
for i,(c,(mu,sd)) in enumerate(zip(['ans','fil','cop','tra'],pairs),1):
 body+=r'\addplot+[fill='+c+',draw='+c+r',error bars/.cd,y dir=both,y explicit] coordinates {('+str(i)+f',{mu:.8f}) +- (0,{sd:.8f})'+r'};'+'\n'
body+=r"""\nextgroupplot[title={(b) Matched training FLOPs},xtick={1,2},xticklabels={Primary,Secondary},ybar,bar width=15pt,xmin=.4,xmax=2.6,ylabel={},legend style={at={(.5,-.24)},anchor=north,legend columns=2,fill=white},enlarge x limits=.12]
"""
for c,col in [('answer','ans'),('trace','tra')]:
 coords=' '.join(f"({i},{g(s,'compute',c,'combination','unseen')['accuracy_mean']*100:.8f}) +- (0,{g(s,'compute',c,'combination','unseen')['accuracy_sd']*100:.8f})" for i,s in [(1,'primary'),(2,'secondary')])
 body+=r'\addplot+[fill='+col+',draw='+col+r',error bars/.cd,y dir=both,y explicit] coordinates {'+coords+r'};'+'\n'
body+=r'\legend{Answer,Trace}\end{groupplot}\end{tikzpicture}'
fig('main_comparison',body)
# Depth results: compute means directly from archived per-seed records.
def depthstat(cond,d,fmt=False):
 rr=[v for v in runs.values() if (v['split'],v['mode'],v['condition'])==('primary','sample',cond)]
 return statistics.mean(v['depth_fmt_by_d' if fmt else 'depth_by_d'][str(d)] for v in rr)*100
body=r"""\begin{tikzpicture}\begin{axis}[width=13.8cm,height=5.0cm,xmin=4.8,xmax=8.2,ymin=-2,ymax=105,xtick={5,6,7,8},ytick={0,25,50,75,100},xlabel={Program depth (training: 1--4)},ylabel={Rate (\%)},legend style={at={(.98,.98)},anchor=north east}]
"""
for cond,fmt,opts,label in [('answer',False,'ans,mark=square*,thick','Answer: final accuracy'),('trace',False,'tra,mark=*,thick','Trace: final accuracy'),('trace',True,'tra,dashed,mark=triangle*,thick','Trace: valid format')]:
 body+=r'\addplot+['+opts+'] coordinates {'+' '.join(f'({d},{depthstat(cond,d,fmt):.8f})' for d in [5,6,7,8])+r'};\addlegendentry{'+label+'}\n'
body+=r'\end{axis}\end{tikzpicture}';fig('depth_boundary',body)
body=r"""\begin{tikzpicture}\begin{axis}[width=13.8cm,height=5.3cm,xmin=0,xmax=112,xtick={0,25,50,75,100},xmajorgrids=true,ymajorgrids=false,xlabel={Strict final-answer accuracy (\%)},ytick={1,2,3,4,5,6},yticklabels={Hide all digits,Latest digits only,Hide latest state,Hide previous string,Hide input,Full context},ymin=.4,ymax=6.6,xbar,bar width=10pt,nodes near coords,nodes near coords style={font=\small,/pgf/number format/fixed,/pgf/number format/precision=2},point meta=x]
"""
for y,mode in enumerate(['no_digits','latest_only','hide_latest','hide_previous','hide_input','visible'],1):
 col='tra' if mode=='visible' else 'ans'
 body+=r'\addplot+[fill='+col+',draw='+col+',bar shift=0pt,nodes near coords style={text=black}] coordinates {('+f"{mech['mask_means'][mode]['correct']*100:.8f},{y}"+')};\n'
body+=r'\end{axis}\end{tikzpicture}';fig('masking',body)
# Individual seed response-mode pairs; all comparisons share their own trained weights.
traw=list(csv.DictReader((D/'transfer/runs.csv').open()))
body=r'\begin{tikzpicture}\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.0cm},width=6.9cm,height=5cm,xmin=-.15,xmax=1.15,ymin=25,ymax=105,xtick={0,1},xticklabels={Direct,Trace},ytick={25,50,75,100},ylabel={Strict accuracy (\%)},legend style={at={(.5,.04)},anchor=south,legend columns=3,fill=white,font=\footnotesize,inner sep=1pt}]'+'\n'
for mode,title in [('sample','20 epochs'),('compute','Matched training FLOPs')]:
 body+=r'\nextgroupplot[title={'+title+'}]\n'
 for seed,col,mark in [(11,'ans','*'),(22,'tra','square*'),(33,'cop','triangle*')]:
  v=[next(float(x['unseen'])*100 for x in traw if (x['mode'],x['task'],x['response'],int(x['seed']))==(mode,'trace',resp,seed)) for resp in ['answer','trace']]
  body+=r'\addplot+['+col+',thick,mark='+mark+'] coordinates {(0,'+str(v[0])+') (1,'+str(v[1])+r')};\addlegendentry{Seed '+str(seed)+'}\n'
body+=r'\end{groupplot}\end{tikzpicture}';fig('paired_modes',body)
checks={'reported_base_groups_verified_against_csv':len(checked_keys),'base_table_groups_checked':len(order)*4,'facts':facts,'input_hashes':{str(p.relative_to(D)):hashlib.sha256(p.read_bytes()).hexdigest() for p in D.rglob('*') if p.is_file() and p.name!='report_numeric_checks.json'}}
(R/'evidence'/'report_numeric_checks.json').write_text(json.dumps(checks,indent=2))
print(json.dumps({'tables':len(list(T.glob('*.tex'))),'figure_sources':len(list(F.glob('*.tex'))),'facts':facts},indent=2))

