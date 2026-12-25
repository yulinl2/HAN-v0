#!/usr/bin/env python3
"""Exact reading of archived HAN benchmark histories; no model or paid execution."""
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
import hashlib,json,sys
p=Path(sys.argv[1])
manifest={
'commit':'c36185728cb386c6c15732cc0c1daf25782f5476',
'files':{
'reports/results/latest.json':'50ec02d6bfe27439322890232e9ddd7b1c524779',
'reports/results/20260408_2057_benchmark_s3.json':'84b78bf365e39ddb63bf48d0430f797dae1df1ac',
'reports/results/20260408_2126_benchmark_s3.json':'6b562ba415e273aec50f45e9df617df2337a31a1',
'scripts/run_full_benchmark.py':'ac549f6b9851f270db3daec4c7be53dd5b908df6',
'src/training/train.py':'4c3c53a1d9f8245ba2d98be8ab930f8f6af50d7f',
'src/training/dataset.py':'27d91a1093acc16a0bc5e84b617714c3b833ffcd',
'src/generators/tree_parity.py':'f32546a8ac6494769380737c0eb5ddc05d2140ab',
'src/generators/segmented_addition.py':'7547f70e800063367572767595434c0fc197f581',
'src/generators/tree_formula.py':'34467848c40a036e078570e9de3b44fb36d20f5d',
'src/generators/sparse_certificate.py':'926e23073c35c38722376f84415b790ab39c0985',
'src/generators/crossblock_match.py':'c18589485a1eac5626c7946a74dbaf8d46da9a2d',
'src/generators/global_hash.py':'e6505e51148ccc88a5a1f1107888d0ec593805aa',
'src/generators/base.py':'38b0630a72575c0fe07df7217bef296db3748bbb'}}
for path,oid in manifest['files'].items():
    b=(p/path).read_bytes()
    assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==oid,path
def load(s):return json.loads((p/'reports/results'/f'{s}.json').read_text(),parse_float=F)
early=load('20260408_2057_benchmark_s3'); later=load('20260408_2126_benchmark_s3'); joint=load('latest')
assert set(later)=={'tree_formula','_metadata'}
assert joint['_metadata']==early['_metadata']
assert all(joint[k]==(later[k] if k=='tree_formula' else early[k]) for k in joint if k!='_metadata')
threshold=F(67,100);budget=200
def summarize(a):
    rows=[]
    for task,v in a.items():
        if task=='_metadata':continue
        for model,r in v['models'].items():
            elapsed=F(0);first=None;at=None
            for h in r['history']:
                elapsed+=h['epoch_time_s']
                if first is None and h['test_acc']>=threshold:first=elapsed
                if elapsed<=budget:at=h['test_acc']
            truebest=max(h['test_acc'] for h in r['history'])
            end=r['history'][-1]['test_acc']
            rows.append(dict(task=task,kind=v['task_type'],model=model,n_epochs=len(r['history']),
                first67=first,at200=at,final=end,max_epoch_accuracy=truebest,
                top_best=r['best_test_acc'],top_final=r['final_test_acc'],top_elapsed=r['elapsed_seconds'],
                history_cost=r['cost_vector']['training_time_s'],epoch_sum=elapsed,seed_best=r['best_test_accs'],
                best_disagreement=r['best_test_acc']!=truebest,final_disagreement=r['final_test_acc']!=end,
                cost_disagreement=r['elapsed_seconds']!=r['cost_vector']['training_time_s']))
    return rows
rows=summarize(joint)
assert len(rows)==24 and sum(x['n_epochs'] for x in rows)==369
assert sum(x['best_disagreement'] for x in rows)==12
assert sum(x['final_disagreement'] for x in rows)==10
assert sum(x['cost_disagreement'] for x in rows)==12
assert sum(any(x[k] for k in ('best_disagreement','final_disagreement','cost_disagreement')) for x in rows)==14
assert all(x['n_epochs']<40 for x in rows)
summary={}
for model in ('htn_oracle','htn_learned','flat_transformer','flat_intermediate'):
    group=[x for x in rows if x['model']==model]
    positive=[x for x in group if x['kind']=='positive'];negative=[x for x in group if x['kind']=='negative_control']
    assert len(positive)==4 and len(negative)==2
    def mean(g,k):return sum(x[k] for x in g)/len(g)
    summary[model]=dict(positive_mean200=mean(positive,'at200'),negative_mean200=mean(negative,'at200'),
          positive_final=mean(positive,'final'),negative_final=mean(negative,'final'),
          ever67=sum(x['first67'] is not None for x in group),
          by200=sum(x['first67'] is not None and x['first67']<=budget for x in group),
          at200_67=sum(x['at200']>=threshold for x in group),
          final67=sum(x['final']>=threshold for x in group),
          accepted_best_seed67=sum(y>=threshold for x in group for y in x['seed_best']),
          retained_training_seconds=sum(x['history_cost'] for x in group))
assert sum(x['accepted_best_seed67'] for x in summary.values())==27
assert sum(x['history_cost'] for x in rows)==F('8729.6')
out=dict(manifest=manifest,phase_elapsed_seconds=[early['_metadata']['elapsed_seconds'],later['_metadata']['elapsed_seconds']],
         phase_elapsed_sum=early['_metadata']['elapsed_seconds']+later['_metadata']['elapsed_seconds'],
         original_tree=[x for x in summarize(early) if x['task']=='tree_formula'],
         all_rows=rows, summaries=summary)
print(json.dumps(out,default=str,indent=2,sort_keys=True))
