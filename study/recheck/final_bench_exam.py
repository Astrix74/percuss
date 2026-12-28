"""终考以后独立复算六种模型：只读留下的标签和六份概率，自己算覆盖、个数、同样大小只报常见部位的对照，区间按规则用种子 0。cnn 另与主评分留下的 2 倍五折概率核对。
用法：python final_bench_exam.py <锁定目录> <bench-results.json>"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
from percuss.anatomy.sites import PATCH_SITE
from percuss.data.pilot import read_pilot
L, R = map(Path, sys.argv[1:3]); D = np.array([0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11]); E = np.eye(15)[PATCH_SITE]; LEFT = np.isin(PATCH_SITE, [0, 1, 2, 3, 4, 5, 13]); J = json.loads(R.read_text()); done = json.loads((L / 'bench/completed.json').read_text()); assert hashlib.sha256(R.read_bytes()).hexdigest() == done['summary_sha256']
def rd(p):
    with np.load(p, allow_pickle=False) as z: return dict(z)
b, t, raw = (rd(L / f'study/{n}.npz') for n in ('beats', 'labels', 'raw')); keep = b['has_pvc'] & b['has_sinus']; site, left = t['site'][keep], t['left'][keep]; k = np.isin(site, D); y = np.searchsorted(D, site[k]); n = len(site)
p = read_pilot(Path('data'), Path('runs')); c = np.array([(p.site == s).sum() for s in D]); order = np.argsort(-c, kind='stable'); rank = np.argsort(order)[y]
# 重抽从全部双心跳病人里抽，部位指标只用其中有部位的人
W = np.vstack((np.ones(n), [np.bincount(i, minlength=n) for i in np.random.default_rng(0).integers(0, n, (2000, n))])); w = W[:, k]; N = w.sum(1); curve = np.column_stack([(w @ (rank < m)) / N for m in range(12)]); worst = 0; low = []
for m in J['models']:
    P = rd(L / f'bench/{m}.npz'); assert (P['included'] == keep).all(); P = P['probability'].astype(float); assert hashlib.sha256((L / f'bench/{m}.npz').read_bytes()).hexdigest() == done['sha256'][m]
    if m == 'cnn': print('cnn 与主评分的 2 倍五折最大差', np.abs(P - raw['x2'][keep]).max())
    out = {q: [] for q in ('site_cover', 'site_size', 'cover_minus_same_size', 'site_loss')}
    for f in range(5):
        q = (P[k, f] @ E)[:, D]; q /= q.sum(1, keepdims=True); o = np.argsort(-q, 1, kind='stable'); s = (np.cumsum(np.take_along_axis(q, o, 1), 1) < .8).sum(1) + 1; hit = (o == y[:, None]).argmax(1) < s; cv, sz = (w @ hit) / N, (w @ s) / N; g = sz.astype(int); h = np.minimum(g + 1, 11); i = np.arange(2001); base = curve[i, g] + (sz - g) * (curve[i, h] - curve[i, g])
        for a, v in (('site_cover', cv), ('site_size', sz), ('cover_minus_same_size', cv - base), ('site_loss', (w @ -np.log(np.clip(q[np.arange(len(y)), y], 1e-15, 1))) / N)): out[a].append(v)
    T = J['models'][m]['metrics']; line = []
    for a, v in out.items():
        if a not in T: a2 = [x for x in T if a.split('_')[-1] in x]; print('没有同名指标', a, a2); continue
        v = np.mean(v, 0); mine = [v[0], *np.quantile(v[1:], [.025, .975])]; its = [T[a]['estimate'], *T[a]['ci95']]; worst = max(worst, np.abs(np.array(mine) - its).max()); line.append(f'{a} {mine[0]:.3f} [{mine[1]:.3f}, {mine[2]:.3f}]')
        if a == 'site_cover': low.append(mine[2] < .8)
        if a == 'cover_minus_same_size': assert (mine[1] > 0) == J['models'][m]['recognizes_sites']
    print(m, '；'.join(line))
assert all(low) == J['universal_failure']; print(n, '人，有部位', k.sum(), '人，与正式结果最大差', worst, '普遍失败', all(low))
