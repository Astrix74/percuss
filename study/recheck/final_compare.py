"""两份独立评分逐项相减。一次用演练，一次用 250 人的假数据，补上演练没有的缺正常心跳、80 人拟合和 40 人抽样。"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, 'docs/reference/ventricle/review')
import final_score as S
from percuss.infer.calibrate import fit
from percuss.study.scoring import score
KEYS = ('x0', 'x1', 'x2', 'x3', 'pvc', 'body')
def flat(v): return [v['estimate'], *v['ci95']]
def pairs(m, r):
    """列出 (名称, 我的, 它的, 是否用到逻辑回归)。"""
    o = [('左侧比例', [m['左侧比例']], None, 0)][:0]
    for a, b in (('主要', 'primary'), ('敏感性', 'sensitivity')):
        x, y = m[a], r[b]; o += [(a + ' 人数', x['人数'], [y['left'], y['n'] - y['left']], 0), (a + ' AUC', x['AUC'], flat(y['methods']['main']['auc']), 0), (a + ' AUC 逻辑', x['AUC_逻辑回归'], flat(y['methods']['logistic']['auc']), 1), (a + ' AUC 差', x['AUC_差'], flat(y['main_minus_control']['auc']), 1),
            (a + ' 损失', x['损失'], flat(y['methods']['main']['loss']), 0), (a + ' 损失 逻辑', x['损失_逻辑回归'], flat(y['methods']['logistic']['loss']), 1), (a + ' 损失 比例', x['损失_比例'], flat(y['methods']['prior']['loss']), 0), (a + ' 损失 差', x['损失_差'], flat(y['main_minus_control']['loss']), 0)]
    s = r['sensitivity']['missing']; o += [('C', [m['C']], [r['primary']['C']], 0), ('缺早搏', m['缺早搏 左右'], [s['left']['pvc'], s['right']['pvc']], 0), ('缺正常', m['缺正常 左右'], [s['left']['sinus'], s['right']['sinus']], 0)]
    x, y = m['外壁'], r['wall']; d = y['differences']['main_minus_prior']['loss']; o += [('外壁 人数', x['人数'], [y['positive'], y['n'] - y['positive']], 0), ('外壁 AUC', x['AUC'], flat(y['methods']['main']['auc']), 0), ('外壁 损失', x['损失'], flat(y['methods']['main']['loss']), 0), ('外壁 比例', x['损失_比例'], flat(y['methods']['prior']['loss']), 0), ('外壁 差', x['损失_差'], flat(d), 0), ('外壁 给出', [x['给出']], [y['report']], 0),
        ('外壁 I AUC', x['I导联'][0], flat(y['methods']['lead_i']['auc']), 1), ('外壁 I 损失', x['I导联'][1], flat(y['methods']['lead_i']['loss']), 1), ('外壁 逻辑 C', [x['逻辑回归'][0]], [y['C']], 0), ('外壁 逻辑 AUC', x['逻辑回归'][1], flat(y['methods']['logistic']['auc']), 1), ('外壁 逻辑 损失', x['逻辑回归'][2], flat(y['methods']['logistic']['loss']), 1)]
    N = {'主模型': 'main', '人数': 'counts', '左右加人数': 'side_counts'}; I = {'loss': 'loss', 'top3': 'top3', 'cover': 'coverage', 'size': 'size', 'AUC': 'auc'}; o.append(('部位 人数', [m['部位']['病人数']], [r['sites']['n']], 0))
    for a, b in N.items():
        for i in ('loss', 'top3', 'cover', 'size'):
            o.append((f'部位 {a} {i}', m['部位'][a][i], flat(r['sites']['methods'][b][I[i]]), 0))
            if a != '主模型': o.append((f'部位 主减{a} {i}', m['部位'][f'主模型减{a}'][i], flat(r['sites']['differences'][f'main_minus_{b}'][I[i]]), 0))
    for k in KEYS:
        for i in ('AUC', 'loss', 'cover', 'size'):
            o.append((f'训练 {k} {i}', m['训练'][k][i], flat(r['training']['methods'][k][I[i]]), 0))
            if k != 'x2': o.append((f'训练 {k}-x2 {i}', m['训练减x2'][k][i], flat(r['training']['differences'][f'{k}_minus_x2'][I[i]]), 0))
    for a, b in (('V2', 'v2'), ('移行比', 'transition')): o += [(a + ' AUC', m[a]['AUC'], flat(r['rules'][b]['auc']), 0), (a + ' 损失', m[a]['损失'], flat(r['rules'][b]['loss']), 1)]
    h = r['confident_half']; o.append(('一半', m['一半']['左'] + m['一半']['右'], [h['left']['correct'], h['left']['n'], h['right']['correct'], h['right']['n']], 0))
    for n, v in m['校准人数'].items():
        w = r['calibration'][str(n)]
        for a, b in (('校准', 'main'), ('只报比例', 'prior')): o.append((f'校准 {n} 人 {a}', v[a], [w[b]] * 3 if w['draws'] == 1 else [w[b]['mean'], *w[b]['ci95']], 1))
    return o
def report(title, m, r):
    P = pairs(m, r); n = sum(len(p[1]) for p in P); w = {k: max(((np.abs(np.array(a, float) - np.array(b, float)).max(), t) for t, a, b, l in P if l == k)) for k in (0, 1)}
    bad = [(t, a, b) for t, a, b, l in P if len(a) != len(b) or np.abs(np.array(a, float) - np.array(b, float)).max() > (1e-4 if l else 1e-6)]
    print(title, f'{len(P)} 项 {n} 个数，不用逻辑回归的最大差 {w[0][0]:.1e}（{w[0][1]}），用逻辑回归的 {w[1][0]:.1e}（{w[1][1]}），超出容差 {len(bad)} 项'); [print('  ', *b) for b in bad]
if __name__ == '__main__':
    report('演练', json.loads(Path('runs/rehearsal/mine.json').read_text()), json.loads(Path('runs/rehearsal/results/results.json').read_text()))
    # 拟合组用没有改动过的 80 人，和正式终考一样
    from percuss.data.pilot import read_pilot
    from percuss.infer.network import network, probabilities
    from safetensors.torch import load_file
    p = read_pilot(Path('data'), Path('runs')); X = np.concatenate((p.ectopic, p.sinus), 1); A = Path('runs/audit/layerspeed-v4/pilot'); Q = []
    for s in range(5): n = network(); n.load_state_dict(load_file(f'runs/library-layerspeed-v4/train-4500-paired/ensemble/model-{s}.safetensors')); Q.append(probabilities(n.eval(), X))
    Z = [np.load(A / f'fold-{f}.npz', allow_pickle=False) for f in range(5)]; F = dict(ids=p.ids, x=X, left=p.left, site=p.site, has_pvc=np.ones(80, bool), has_sinus=p.has_sinus, seeds=np.stack(Q, 1), **{k: np.stack([q[k] for q in Z], 1) for k in KEYS})
    for seed in range(4):
        rng = np.random.default_rng(seed); i = rng.choice(80, 250); G = {k: v[i].copy() for k, v in F.items()}; G['ids'] = np.array([str(9000000 + 7 * j) for j in range(250)]); G['x'] = (G['x'] + rng.normal(0, .3, G['x'].shape)).astype(np.float32); keep = {}
        for k in ('seeds', *KEYS): q = G[k] ** rng.uniform(.3, 1.5, (250, 1, 1)) * rng.lognormal(0, 1.2, (250, 1, 48)); G[k] = (q / q.sum(-1, keepdims=True)).astype(np.float32)
        a = rng.random(250); G['has_pvc'] = a > .06; G['has_sinus'] = rng.random(250) > .08; G['x'][~G['has_pvc'], :8] = 0; G['x'][~G['has_sinus'], 8:] = 0
        for k in ('seeds', *KEYS): G[k][~G['has_pvc']] = 0
        r, _ = score(F, G, fit(F['seeds'].mean(1, dtype=float), F['left'], F['site'])); dd = lambda d: dict(ids=d['ids'], left=d['left'], site=d['site'], ectopic=d['x'][:, :8], sinus=d['x'][:, 8:], has_pvc=d['has_pvc'], has_sinus=d['has_sinus'], P=d['seeds'].astype(float).mean(1))
        m = S.score(dd(F), dd(G), {k: G[k].transpose(1, 0, 2).astype(float) for k in KEYS}); print('  缺早搏', m['缺早搏 左右'], '缺正常', m['缺正常 左右'], '主要分析', m['主要']['人数']); report(f'假数据 {seed}', m, json.loads(json.dumps(r, default=float)))
