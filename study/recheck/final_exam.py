"""终考以后的独立复算：只读终考留下的心跳、标签和原始概率，用另写的程序重新评分，再与 study/results.json 逐项对照。
用法：python final_exam.py <留档目录> <拟合资料 train.npz> <results.json> <自己的结果存到哪里>"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import final_score as S
from final_compare import KEYS, report
H, T, R, O = map(Path, sys.argv[1:5]); done = json.loads((H / 'completed.json').read_text()); z = {}
for n in ('beats', 'labels', 'raw'):
    b = (H / f'{n}.npz').read_bytes(); assert hashlib.sha256(b).hexdigest() == done['sha256'][f'{n}.npz'], n
    with np.load(H / f'{n}.npz', allow_pickle=False) as q: z.update(dict(q))
with np.load(T, allow_pickle=False) as q: t = dict(q)
def d(v): return dict(ids=v['ids'], left=v['left'], site=v['site'], ectopic=v['x'][:, :8], sinus=v['x'][:, 8:], has_pvc=v['has_pvc'], has_sinus=v['has_sinus'], P=v['seeds'].astype(float).mean(1))
m = S.score(d(t), d(z), {k: z[k].transpose(1, 0, 2).astype(float) for k in KEYS}); O.write_text(json.dumps(m, ensure_ascii=False, indent=1)); print('自己的结果已存', O, len(z['ids']), '人')
assert hashlib.sha256(R.read_bytes()).hexdigest() == done['summary_sha256']; report('终考', json.loads(O.read_text()), json.loads(R.read_text()))
