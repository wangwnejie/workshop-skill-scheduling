"""汇总论文表2~表4。用法: python make_tables.py results/results_all.json  或  python make_tables.py out"""
import json, glob, sys, os
import numpy as np
from scipy import stats
D = sys.argv[1] if len(sys.argv) > 1 else 'out'
def _loader(D):
    """结果可以是 run_all.py 输出的文件夹（每个实验一个json），也可以是合并后的 results_all.json"""
    if os.path.isfile(D):
        allr = json.load(open(D, encoding='utf-8'))
        return lambda n: allr[n]
    return lambda n: json.load(open(os.path.join(D, n + '.json')))
L = _loader(D)
def col(m, k, seeds=range(1, 9), pre='main'): return np.array([L(f'{pre}_{m}_{s}')[k] for s in seeds])
print('表2 主实验（8个种子均值±标准差）')
for m in ['fixed', 'rule', 'static', 'ai']:
    print(m, *[f"{k}={col(m,k).mean():.2f}±{col(m,k).std(ddof=1):.2f}" for k in ['fulfill', 'ot_week', 'wk_std', 'defect']])
print('技能MAE: AI', round(col('ai','mae_ai').mean(),3), ' 静态', round(col('ai','mae_static').mean(),3))
for k in ['fulfill', 'ot_week', 'wk_std']:
    print('本文 vs 静态+MILP', k, 'p =', round(stats.ttest_rel(col('ai',k), col('static',k)).pvalue, 4))
print('表3 消融')
for m in ['ai', 'ai_notrain', 'ai_nobal']:
    print(m, *[f"{k}={col(m,k).mean():.2f}" for k in ['ot_week', 'wk_std', 'multi', 'min_skilled']])
print('表4 敏感性（种子1~3）')
s3 = range(1, 4)
print('基准', 'static OT', col('static','ot_week',s3).mean().round(2), 'ai OT', col('ai','ot_week',s3).mean().round(2),
      'ai fulfill', col('ai','fulfill',s3).mean().round(2), 'ai MAE', col('ai','mae_ai',s3).mean().round(3))
names = sorted(json.load(open(D, encoding='utf-8')).keys()) if os.path.isfile(D) else [os.path.basename(f)[:-5] for f in glob.glob(os.path.join(D, '*.json'))]
for nm in sorted(n for n in names if n.startswith('sens_') and n.endswith('_ai_1')):
    tag = nm[5:-5]
    ai = [L(f'sens_{tag}_ai_{s}') for s in s3]
    row = f"{tag}: ai fulfill={np.mean([r['fulfill'] for r in ai]):.2f} OT={np.mean([r['ot_week'] for r in ai]):.2f} MAE={np.mean([r['mae_ai'] for r in ai]):.3f} 静态矩阵MAE={np.mean([r['mae_static'] for r in ai]):.3f}"
    if f'sens_{tag}_static_1' in names:
        st = [L(f'sens_{tag}_static_{s}') for s in s3]
        row += f" | static fulfill={np.mean([r['fulfill'] for r in st]):.2f} OT={np.mean([r['ot_week'] for r in st]):.2f}"
    print(row)
