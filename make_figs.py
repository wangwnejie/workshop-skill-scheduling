"""由实验结果绘制论文图2、图3。用法: python make_figs.py results/results_all.json  或  python make_figs.py out   （图片保存在当前目录）"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D = sys.argv[1] if len(sys.argv) > 1 else 'out'
plt.rcParams.update({'font.family': ['Liberation Serif', 'Noto Serif CJK SC', 'SimSun'], 'font.size': 9,
                     'axes.unicode_minus': False, 'xtick.direction': 'in', 'ytick.direction': 'in',
                     'xtick.top': True, 'ytick.right': True, 'legend.frameon': False})
def _loader(D):
    """结果可以是 run_all.py 输出的文件夹（每个实验一个json），也可以是合并后的 results_all.json"""
    if os.path.isfile(D):
        allr = json.load(open(D, encoding='utf-8'))
        return lambda n: allr[n]
    return lambda n: json.load(open(os.path.join(D, n + '.json')))
L = _loader(D)
S = range(1, 9); day = np.arange(1, 41)

# 图2
ca = np.mean([L(f'main_ai_{s}')['mae_ai_curve'] for s in S], 0)
cs = np.mean([L(f'main_ai_{s}')['mae_static_curve'] for s in S], 0)
od = {m: np.mean([L(f'main_{m}_{s}')['ot_day'] for s in S], 0) for m in ['fixed', 'static', 'ai']}
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.35))
ax = axs[0]
ax.plot(day, cs, 'k--', lw=1.1, label='静态技能矩阵'); ax.plot(day, ca, 'k-', lw=1.1, label='AI技能估计')
ax.axvline(15.5, color='0.5', lw=0.7, ls=':'); ax.text(16, 0.075, '人员更替', fontsize=7, color='0.3')
ax.set(xlabel='评估天数/d', ylabel='平均绝对误差', ylim=(0, 0.2), xlim=(0, 41)); ax.legend(loc='upper left', fontsize=7)
ax.set_title('(a) 技能估计误差', y=-0.42)
ax = axs[1]
for m, ls, mk, lb in [('fixed', '-', 's', '固定岗位'), ('static', '--', '^', '静态矩阵+MILP'), ('ai', '-', 'o', '本文方法')]:
    ax.plot(day, od[m], color='k', ls=ls, marker=mk, ms=2.6, lw=0.9, mfc='white' if m != 'ai' else 'k', label=lb)
ax.set(xlabel='评估天数/d', ylabel='日加班工时/h', xlim=(0, 41), ylim=(0, 85))
ax.legend(loc='upper center', fontsize=7, ncol=3, columnspacing=0.6, handlelength=1.6)
ax.set_title('(b) 日加班工时', y=-0.42)
fig.tight_layout(w_pad=1.5); fig.savefig('fig2.png', dpi=600, bbox_inches='tight'); plt.close(fig)

# 图3
def load(pref, vals, m):
    return {v: (np.mean([L(f'{pref}_{v}_{m}_{s}')['fulfill'] for s in range(101, 106)]),
                np.mean([L(f'{pref}_{v}_{m}_{s}')['ot_week'] for s in range(101, 106)])) for v in vals}
A = [0.0, 0.05, 0.1, 0.15]; Dm = [1.0, 1.1, 1.2, 1.3]
ra = {m: load('abs', A, m) for m in ['fixed', 'static', 'ai']}; rd = {m: load('dem', Dm, m) for m in ['fixed', 'static', 'ai']}
sty = {'fixed': dict(ls=':', marker='s', label='固定岗位'), 'static': dict(ls='--', marker='o', label='静态矩阵+MILP'),
       'ai': dict(ls='-', marker='D', label='本文方法')}
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.3))
for j, (rr, vv, xl, xs) in enumerate([(ra, A, '缺勤率/%', [0, 5, 10, 15]), (rd, Dm, '需求系数', Dm)]):
    for q in (0, 1):
        ax = axs[2 * j + q]
        for m in ['fixed', 'static', 'ai']:
            ax.plot(xs, [rr[m][v][q] for v in vv], color='k', mfc='white', ms=3.5, lw=1, **sty[m])
        ax.set(xlabel=xl, ylabel='订单达成率/%' if q == 0 else '人均周加班/h', xticks=xs)
        ax.set_title(f'({"abcd"[2 * j + q]})', y=-0.5); ax.margins(x=0.08, y=0.1)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.6); fig.savefig('fig3.png', dpi=600, bbox_inches='tight'); plt.close(fig)
print('saved fig2.png fig3.png')
