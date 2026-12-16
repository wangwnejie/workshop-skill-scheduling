"""导出主实验（本文方法，种子1~8）仿真生成的全部报工记录为CSV。用法: python export_data.py data"""
import os, sys, csv
import shopsim
OUT = sys.argv[1] if len(sys.argv) > 1 else 'data'
os.makedirs(OUT, exist_ok=True)
FEAT = ['认证等级', '本工位累计工时对数', '同类工位累计工时对数', '距上次作业天数', '近期效率EWMA',
        '本工位报工次数', '同类工位最高等级', '工位类别']
for seed in range(1, 9):
    r, sh = shopsim.run('ai', seed, return_shop=True)
    with open(os.path.join(OUT, f'reports_seed{seed}.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['天', '员工', '工位', '工时h', '产量件', '不良数', '真实技能theta'] + FEAT + ['有效效率'])
        for m, x, y in zip(sh.records_meta, sh.records_X, sh.records_y):
            w.writerow([m[0], m[1], m[2], m[3], round(m[4], 2), m[5], round(m[6], 4)] + [round(float(v), 4) for v in x] + [round(y, 4)])
    with open(os.path.join(OUT, f'stations_seed{seed}.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(['工位', '类别', '标准产能件每h', '最大定员'])
        for s in range(sh.S): w.writerow([s, int(sh.types[s]), round(float(sh.rate[s]), 2), int(sh.W[s])])
    print(seed, len(sh.records_y), r['fulfill'])
