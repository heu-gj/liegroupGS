"""Preserve initial derived summaries, correct tuple/list histogram formatting only."""
from common import *
import shutil

def main():
    dev=OUT/'development';dev.mkdir(exist_ok=True)
    src=CODE/'audit.py';shutil.copy2(src,dev/'audit_before_histogram_format_correction.py')
    s=src.read_text();assert 'branch_ranks.count(r)' in s
    src.write_text(s.replace('branch_ranks.count(r)','list(map(tuple,branch_ranks)).count(r)'))
    raw=torch.load(OUT/'jacobians.pt',map_location='cpu',weights_only=False)['jacobians'];correction={}
    for name,size in [('A',3),('C',10)]:
        rr=[tuple(spectral(z)['numeric_rank'] for z in j.split(size,0)) for j in raw[name]['right_local']]
        correction[name]={str(r):rr.count(r) for r in sorted(set(rr))}
    for fname in ['jacobian_complementarity_audit.json','effective_rank_audit.json']:
        data=read(OUT/fname);(OUT/fname).rename(dev/('before_histogram_format_correction_'+fname))
        summary=data['summary'] if 'summary' in data else data['jacobian_summary']
        for n in correction:summary[n]['branch_rank_counts']=correction[n]
        write(fname,data)
    write('development/histogram_correction.json',dict(reason='branch rank values stored as lists, histogram keys converted to tuples; count comparison originally returned zero',corrected_histograms=correction,raw_jacobians_changed=False,any_formula_or_probe_or_threshold_change=False))
if __name__=='__main__':setup();main()
