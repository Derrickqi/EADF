from pathlib import Path
import hashlib, csv, math, statistics
R=Path(__file__).resolve().parents[1]
def rows(p):
    with (R/p).open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
for line in (R/'SHA256SUMS.txt').read_text().splitlines():
    h,p=line.split('  ',1); assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p
a=rows('results/stage9_9def_results/official.csv')
assert len(a)==24
b=rows('results/stage9_9g_results/probe.csv')
assert len(b)==600
c=rows('results/stage9_9g_results/summary.csv')
assert len(c)==24
assert all(float(x['warning_folds'])==0 for x in c)
d=rows('results/stage9_7bc_results/raw_results.csv')
assert len(d)==19200
print('PASS: checksums, 24 official comparisons, 600 convergence fits, 24 probe summaries, 19200 historical fits')
print('Scope: archive integrity and selected aggregate counts; no model training or independent prediction replay.')
