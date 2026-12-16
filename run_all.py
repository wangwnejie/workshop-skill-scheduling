"""复现论文全部实验：主实验(表1、图2)、消融(表2)、鲁棒性(图3)、参数敏感性(表3)。
用法: python run_all.py [输出目录]   （默认 ./out，单个任务结果存为 json，已存在则跳过）
"""
import json, os, sys, itertools
from multiprocessing import Pool
import numpy as np
import shopsim

OUT = sys.argv[1] if len(sys.argv) > 1 else 'out'


def jobs():
    J = []
    for s in range(1, 9):
        for m in ['fixed', 'rule', 'static', 'ai', 'ai_notrain', 'ai_nobal']:
            J.append((f'main_{m}_{s}', m, s, {}))
    for s in range(101, 106):
        for a in [0.0, 0.05, 0.10, 0.15]:
            for m in ['fixed', 'static', 'ai']:
                J.append((f'abs_{a}_{m}_{s}', m, s, dict(absence=a, eval_days=20)))
        for d in [1.0, 1.1, 1.2, 1.3]:
            for m in ['fixed', 'static', 'ai']:
                J.append((f'dem_{d}_{m}_{s}', m, s, dict(demand_factor=d, eval_days=20)))
    sens = {'eta': [0.03, 0.08], 'lam': [0.002, 0.008], 'cross_rate': [0.15, 0.5], 'fatigue': [0.92, 1.0]}
    for s in range(1, 4):
        for k, vals in sens.items():
            for v in vals:
                for m in ['static', 'ai']:
                    J.append((f'sens_{k}_{v}_{m}_{s}', m, s, {k: v}))
        for k, vals in {'gb_trees': [100, 300], 'gb_lr': [0.05, 0.12], 'fatigue_model': [0.92, 1.0]}.items():
            for v in vals:
                J.append((f'sens_{k}_{v}_ai_{s}', 'ai', s, {k: v}))
    return J


def work(job):
    name, m, s, ov = job
    path = os.path.join(OUT, name + '.json')
    if os.path.exists(path): return name
    r = shopsim.run(m, s, ov)
    r = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
    r['mae_ai_curve'] = [float(x) for x in r['mae_ai_curve']]
    r['mae_static_curve'] = [float(x) for x in r['mae_static_curve']]
    r['ot_day'] = [float(x) for x in r['ot_day']]
    r['status'] = [int(x) for x in r['status']]
    with open(path + '.tmp', 'w') as f: json.dump(dict(job=[name, m, s, ov], **r), f)
    os.replace(path + '.tmp', path)
    return name


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    J = jobs()
    print(len(J), 'jobs', flush=True)
    with Pool(int(os.environ.get('NPROC', 2))) as p:
        for i, n in enumerate(p.imap_unordered(work, J)):
            print(i + 1, n, flush=True)
