#!/usr/bin/env python3
"""No training/model calls. Rebuild deterministic synthetic examples from exact archived generator snapshot.

Verify labels via independent arithmetic on presented text, except the hidden matching
negative-control (where oracle needs the separately supplied matching). Archive only has
aggregate accuracies, not historical per-example model predictions.
"""
import sys,re,json,itertools,collections
from fractions import Fraction as F
from pathlib import Path
SRC=Path(sys.argv[1])
sys.path.insert(0,str(SRC))
from scripts.run_full_benchmark import TASKS,_import_class
from collections import Counter
def sparse_cert_count(text):
    c=0
    for m in re.finditer(r'header_key=(\S+) witness_key=(\S+) a=(\d+) b=(\d+) tag=(\d+)',text):
        h,w,a,b,t=m.groups()
        if h==w and (int(a)+int(b))%10==int(t):c+=1
    return c
def matchings(items):
    if not items:yield ();return
    i,*rest=items
    for j in rest:
        for z in matchings([k for k in rest if k!=j]):yield ((i,j),)+z
PAIRS=list(matchings(list(range(8))))
assert len(PAIRS)==105 and len(set(PAIRS))==105
def pair_out(n,mat):return sum((n[i]+n[j])%3==0 for i,j in mat)%2
def oracle(name,e):
    t=e.input_text
    if name=='tree_parity':
        return str(sum(l.split().count('R1') for l in t.splitlines() if l.startswith('Region '))%2)
    if name=='segmented_addition':
        a=re.search(r'^A: ([01]+)$',t,re.M)[1]; b=re.search(r'^B: ([01]+)$',t,re.M)[1]
        return str(int(int(a,2)+int(b,2)>=1<<len(a)))
    if name=='tree_formula':
        nodes={}
        for l in t.splitlines():
            if l.startswith('Node'):
                k,v=l.split(' = ',1);nodes[k]=v
        def rec(k):
            x=nodes[k]
            if x in ('0','1'):return int(x)
            op,args=x.split('(',1);z=[rec(y.strip()) for y in args[:-1].split(',')]
            return {'AND':int(all(z)),'OR':int(any(z)),'XOR':sum(z)%2,'NAND':int(not all(z)),'NOR':int(not any(z)),'MAJ':int(2*sum(z)>len(z))}[op]
        return str(rec('Node0'))
    if name=='sparse_certificate':
        return 'TRUE' if sparse_cert_count(t)>=2 else 'FALSE'
    if name=='crossblock_match':
        n=[x.count('1') for x in re.findall(r'^Block \d+: ([01]+)$',t,re.M)]
        # Hidden pairing not visible in input_text; independent arithmetic conditioned on it.
        return str(pair_out(n,e.raw_structured_input['matching']))
    if name=='global_hash':
        A,B,P=map(int,re.search(r'\(\(state \* (\d+)\) XOR token_i XOR \((\d+) \* i\)\) mod (\d+)',t).groups())
        accept=set(map(int,re.search(r'Accept set: \{([^}]+)\}',t)[1].split(', ')))
        tokens=list(map(int,re.search(r'Sequence:\n([^\n]+)',t)[1].split()))
        state=0
        for i,x in enumerate(tokens):state=((A*state)^x^(B*i))%P
        return 'TRUE' if state in accept else 'FALSE'
    raise ValueError(name)
archive=json.loads((SRC/'reports/results/latest.json').read_text())
result={}
cross=[]
sparse=[]
for name,d in TASKS.items():
    result[name]={}
    for seed in archive['_metadata']['seeds']:
        g=_import_class(d['gen_cls'])(_import_class(d['cfg_cls'])(**d['cfg_kwargs']),seed=seed)
        # As in runner: generate train first, then test with shifted seed.
        train=g.generate_dataset('train',1000,base_seed=seed)
        test=g.generate_dataset('test',200,base_seed=seed+100000)
        mismatches=[i for i,e in enumerate(test) if oracle(name,e)!=e.target]
        labels=Counter(e.target for e in test)
        train_labels=Counter(e.target for e in train)
        mode=min(train_labels,key=lambda k:(-train_labels[k],k))
        result[name][str(seed)]={'test_label_counts':dict(labels),'independent_oracle_mismatches':mismatches,
                                'max_class_accuracy':str(F(max(labels.values()),200)),
                                'train_majority_label':mode,'train_majority_test_accuracy':str(F(labels[mode],200)),
                                'over256_words':sum(len(e.input_text.split())>256 for e in test)}
        if name=='crossblock_match':
            for e in test:
                n=[x.count('1') for x in re.findall(r'^Block \d+: ([01]+)$',e.input_text,re.M)]
                p1=sum(pair_out(n,m) for m in PAIRS)
                pred=int(p1*2>=105)
                cross.append((p1,pred==int(e.target)))
        if name=='sparse_certificate':
            for e in test:
                full=sparse_cert_count(e.input_text)
                flat=sparse_cert_count(' '.join(e.input_text.split()[:256]))
                # Actual oracle gets up to 8 docs × 64 word tokens.
                routed=sum(sparse_cert_count(' '.join(d['document_text'].split()[:64]))
                           for d in e.oracle_structure['doc_agents'][:8])
                sparse.append((full,flat,routed,e.target=='TRUE'))
    declared=archive[name]['data_stats']['test_label_dist']
    result[name]['seed42_archive_label_counts_equal']=(result[name]['42']['test_label_counts']==declared)
r={'tasks':result,'crossblock':{'n':len(cross),'ambiguous_visible':sum(0<p<105 for p,_ in cross),
      'mean_conditional_bayes_accuracy':str(F(sum(max(p,105-p) for p,_ in cross),105*len(cross))),
      'realized_map_correct':sum(c for _,c in cross),'p1_histogram':dict(Counter(p for p,_ in cross))},
   'sparse':{'n':len(sparse),'true_positive':sum(t for _,_,_,t in sparse),
             'flat_visible_all_valid_certificates':sum(a==b for a,b,_,_ in sparse),
             'flat_positive_with_two_visible_witnesses':sum(t and b>=2 for _,b,_,t in sparse),
             'flat_conservative_rule_correct':sum((b>=2)==t for _,b,_,t in sparse),
             'oracle_visible_all_valid_certificates':sum(a==c for a,_,c,_ in sparse),
             'oracle_positive_with_two_visible_witnesses':sum(t and c>=2 for _,_,c,t in sparse)}}
print(json.dumps(r,indent=2,sort_keys=True))
