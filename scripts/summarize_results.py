"""Recompute the published counts from all released episode rows; no GPU needed."""
import collections, json
from pathlib import Path
r=Path(__file__).resolve().parents[1]
rows=json.loads((r/'results/episodes.json').read_text())
group=collections.defaultdict(lambda: {'episodes':0,'successes':0,'model_calls':0,'input_tokens':0})
for x in rows:
    key=' / '.join(str(x[k]) for k in ['training_seed','scenario','condition','variant'] if k in x)
    d=group[key];d['episodes']+=1;d['successes']+=int(x['success'])
    for k in ['model_calls','input_tokens']:d[k]+=x.get(k,0)
print(json.dumps({'total_episodes':len(rows),'groups':dict(sorted(group.items()))},indent=2))
