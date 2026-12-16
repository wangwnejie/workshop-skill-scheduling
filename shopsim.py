"""制造车间人员技能管理与智能排班仿真（论文《基于人工智能的制造车间人员技能管理与智能排班系统设计》配套代码）

包含：车间仿真环境（式(6)学习遗忘模型）、有效效率计算（式(1)）、梯度提升技能估计（式(2)）、
日排班混合整数规划（式(3)~(5)，HiGHS求解）及固定岗位、规则排班两种对比方法。
所有随机过程由 seed 控制，同一 seed 下各方法面对相同的需求与缺勤序列。
"""
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
from sklearn.ensemble import GradientBoostingRegressor

DEFAULT = dict(
    n_workers=40, types=[0, 0, 0, 0, 1, 1, 1, 1, 2, 2],
    eta=0.05, lam=0.004, theta_min=0.05, cross_rate=0.3,       # 学习率、遗忘率、技能下限、同类工位联动学习比例
    kappa=0.85, fatigue=0.96, noise=0.08, cert_sd=0.45,          # 加班效率折扣、疲劳系数、日波动、认证误差
    absence=0.05, demand_factor=1.2, base_ratio=0.62,            # 缺勤率、需求系数（1.2对应满员产能的74.4%）
    rush_p=0.10, rush_mult=1.3,
    warm_days=20, eval_days=40, days_per_week=5, week_cap=48.0, reassign_p=0.135,
    turnover_day=15, n_leave=3,
    # MILP 成本参数
    alpha=0.002, c_ot=0.35, gamma=0.02, c_f=0.30, beta=0.6, C_star=6, e_min=0.45, e_skill=0.75,
    time_limit=15.0, mip_gap=0.002,
    # 梯度提升树
    gb_trees=200, gb_lr=0.08, gb_depth=3, retrain_every=5,
)


def true_eff(theta):
    """真实有效效率 e=(0.25+0.85θ)(1-q)，q=0.01+0.10(1-θ)^2"""
    q = 0.01 + 0.10 * (1 - theta) ** 2
    return (0.25 + 0.85 * theta) * (1 - q), q


class Shop:
    def __init__(self, P, seed):
        self.P = P
        self.rng = np.random.default_rng(seed)           # 环境随机数（需求、缺勤、人员）
        self.prng = np.random.default_rng(seed + 10_000)  # 生产随机数（作业波动、不良）
        r = self.rng
        self.types = np.array(P['types']); S = len(self.types); n = P['n_workers']
        self.S, self.n = S, n
        self.rate = r.uniform(10, 30, S)
        while True:
            W = r.integers(3, 7, S)
            if W.sum() >= n + 4: break
        self.W = W
        # 本岗位分配：按定员比例分配40人，且不超过定员
        home = np.repeat(np.arange(S), np.floor(n * W / W.sum()).astype(int))
        while len(home) < n:
            cnt = np.bincount(home, minlength=S); s = np.argmax(W - cnt); home = np.append(home, s)
        self.home = r.permutation(home)
        self.theta = np.zeros((n, S))
        for i in range(n): self._new_worker(i, r.uniform(0.55, 0.95))
        # 需求序列（提前生成，保证各方法一致）
        T = P['warm_days'] + P['eval_days']
        self.base = P['base_ratio'] * P['demand_factor'] * W * 8 * self.rate
        wd = np.array([1.04, 1.0, 0.98, 1.0, 0.98]); ar = 0.0; D = []
        for t in range(T):
            ar = 0.5 * ar + r.normal(0, 0.04)
            d = self.base * wd[t % 5] * (1 + ar) * (1 + r.normal(0, 0.05, S))
            d *= np.where(r.random(S) < P['rush_p'], P['rush_mult'], 1.0)
            D.append(d)
        self.D = np.array(D)
        self.absent = r.random((T, n)) < P['absence']
        self.leave_draw = r.random(10)
        # 状态
        self.level = self._certify(np.arange(n))
        self.cum_h = np.zeros((n, S)); self.last = np.full((n, S), -999); self.nrep = np.zeros((n, S))
        self.ewma = np.full((n, S), -1.0); self.week_h = np.zeros(n); self.ot_prev = np.zeros(n, bool)
        self.records_X, self.records_y, self.records_meta = [], [], []
        self.log = []   # 每日指标

    def _new_worker(self, i, home_theta):
        r = self.rng; P = self.P; S = self.S
        th = np.full(S, P['theta_min'])
        for s in range(S):
            if s == self.home[i]: th[s] = home_theta
            elif self.types[s] == self.types[self.home[i]]:
                if r.random() < 0.6: th[s] = r.uniform(0.15, 0.6)
            elif r.random() < 0.1: th[s] = r.uniform(0.05, 0.3)
        self.theta[i] = th

    def _certify(self, idx):
        lv = np.clip(np.round(4 * self.theta[idx] + self.rng.normal(0, self.P['cert_sd'], (len(idx), self.S))), 0, 4)
        if hasattr(self, 'level'):
            self.level[idx] = lv; return self.level
        return lv

    # ---------- 特征与技能估计 ----------
    def features(self, t):
        n, S = self.n, self.S; X = np.zeros((n, S, 8))
        same = self.types[None, :] == self.types[:, None]
        for s in range(S):
            m = same[s].copy(); m[s] = False
            X[:, s, 0] = self.level[:, s]
            X[:, s, 1] = np.log1p(self.cum_h[:, s])
            X[:, s, 2] = np.log1p(self.cum_h[:, m].sum(1))
            X[:, s, 3] = np.minimum(t - self.last[:, s], 60)
            X[:, s, 4] = self.ewma[:, s]
            X[:, s, 5] = self.nrep[:, s]
            X[:, s, 6] = self.level[:, same[s]].max(1)
            X[:, s, 7] = self.types[s]
        return X

    def static_est(self):
        e, _ = true_eff(self.level / 4.0); return e

    def true_expected(self):
        e, _ = true_eff(self.theta); return e

    # ---------- 执行一天 ----------
    def step(self, t, assign):
        """assign: dict i -> (s, k)，k=0 为8 h班，k=1 为10 h班；返回当日产量、不良"""
        P = self.P; S = self.S; X = self.features(t)
        good = np.zeros(S); tot = np.zeros(S); defect = 0.0; ot_today = np.zeros(self.n, bool)
        hours = np.zeros(self.n); worked = np.zeros((self.n, S), bool)
        for i, (s, k) in assign.items():
            h = 10.0 if k == 1 else 8.0; heq = min(h, 8) + P['kappa'] * max(h - 8, 0)
            base, q = true_eff(self.theta[i, s]); base = 0.25 + 0.85 * self.theta[i, s]
            perf = base * (1 + self.prng.normal(0, P['noise'])) * (P['fatigue'] if self.ot_prev[i] else 1.0)
            N = max(perf, 0.01) * self.rate[s] * heq
            B = self.prng.binomial(max(int(round(N)), 1), q)
            g = max(N - B, 0.0); e_obs = g / (self.rate[s] * heq)
            self.records_X.append(X[i, s].copy()); self.records_y.append(e_obs)
            self.records_meta.append((t, i, s, h, N, B, float(self.theta[i, s])))
            good[s] += g; tot[s] += N; defect += B
            self.cum_h[i, s] += h; self.last[i, s] = t; self.nrep[i, s] += 1
            self.ewma[i, s] = e_obs if self.ewma[i, s] < 0 else 0.7 * self.ewma[i, s] + 0.3 * e_obs
            hours[i] = h; ot_today[i] = k == 1; worked[i, s] = True
        # 学习与遗忘（式(6)）
        same = self.types[None, :] == self.types[:, None]
        learned = np.zeros_like(worked)
        for i, (s, k) in assign.items():
            h = hours[i]; th = self.theta[i]
            th[s] += P['eta'] * (1 - th[s]) * h / 8
            m = same[s].copy(); m[s] = False
            th[m] += P['cross_rate'] * P['eta'] * (1 - th[m]) * h / 8
            learned[i, m] = True
        idle = ~(worked | learned)
        self.theta[idle] = np.maximum(P['theta_min'], (1 - P['lam']) * self.theta[idle])
        self.week_h += hours; self.ot_prev = ot_today
        return good, tot, defect, hours

    def end_of_day(self, t, day_in_eval):
        P = self.P
        if (t + 1) % P['days_per_week'] == 0: self.week_h[:] = 0
        if day_in_eval == P['turnover_day'] - 1:      # 第15天末3名熟练员工离职
            home_th = self.theta[np.arange(self.n), self.home]
            top = np.argsort(-home_th)[:10]
            leave = top[np.argsort(self.leave_draw)[:P['n_leave']]]
            for i in leave:
                self._new_worker(i, self.rng.uniform(0.3, 0.5))
                self.cum_h[i] = 0; self.last[i] = -999; self.nrep[i] = 0; self.ewma[i] = -1
                self.ot_prev[i] = False
            self._certify(leave)


# ---------------- 排班方法 ----------------
def sched_fixed(sh, t, present, est):
    P = sh.P; assign = {}
    for s in range(sh.S):
        ws = [i for i in present if sh.home[i] == s][:sh.W[s]]
        cap = sum(8 * est[i, s] for i in ws) * sh.rate[s]
        ot = cap < sh.D[t, s]
        for i in ws:
            assign[i] = (s, 1 if (ot and sh.week_h[i] + 10 <= P['week_cap']) else 0)
    return assign


def sched_rule(sh, t, present, est):
    P = sh.P; assign = {}; free = set(present); need = sh.D[t] / sh.rate  # 标准工时
    cap = np.zeros(sh.S); cnt = np.zeros(sh.S, int)
    for s in np.argsort(-sh.D[t]):
        cand = sorted([i for i in free if est[i, s] >= P['e_min']], key=lambda i: -sh.level[i, s])
        for i in cand:
            if cap[s] >= need[s] or cnt[s] >= sh.W[s]: break
            assign[i] = (s, 0); free.discard(i); cap[s] += 8 * est[i, s]; cnt[s] += 1
    for i in sorted(free, key=lambda i: -est[i].max()):
        gaps = [(need[s] - cap[s], s) for s in range(sh.S) if cnt[s] < sh.W[s] and est[i, s] >= P['e_min']]
        if not gaps: continue
        g, s = max(gaps); assign[i] = (s, 0); cap[s] += 8 * est[i, s]; cnt[s] += 1
    for s in range(sh.S):
        if cap[s] < need[s]:
            for i in [i for i, (ss, k) in assign.items() if ss == s]:
                if sh.week_h[i] + 10 <= P['week_cap']:
                    assign[i] = (s, 1); cap[s] += 2 * P['kappa'] * est[i, s]
                if cap[s] >= need[s]: break
    return assign


def sched_milp(sh, t, present, est, P=None, stats=None):
    """式(3)~(5)：min Σu_s + Σc_isk x_isk"""
    P = P or sh.P; S = sh.S
    H = [8.0, 8.0 + 2 * P['kappa']]; hreal = [8.0, 10.0]
    need = sh.D[t] / sh.rate
    Cs = np.array([sum(1 for i in present if est[i, s] >= P['e_skill']) for s in range(S)])
    vars_ = []; cost = []
    for i in present:
        phi = P['fatigue_model'] if sh.ot_prev[i] else 1.0
        for s in range(S):
            if est[i, s] < P['e_min']: continue
            for k in (0, 1):
                if sh.week_h[i] + hreal[k] > P['week_cap']: continue
                c = P['alpha'] * H[k]
                if k == 1: c += P['c_ot'] + P['gamma'] * sh.week_h[i] + P['c_f'] * sh.ot_prev[i]
                if k == 0 and P['e_min'] <= est[i, s] < P['e_skill'] and Cs[s] < P['C_star']:
                    c -= P['beta'] * (P['C_star'] - Cs[s]) / P['C_star']
                vars_.append((i, s, k, H[k] * est[i, s] * phi)); cost.append(c)
    nx = len(vars_); nv = nx + S
    c = np.r_[np.array(cost), np.ones(S)]
    widx = {i: j for j, i in enumerate(present)}
    A = lil_matrix((len(present) + 2 * S, nv)); lb = []; ub = []
    for j, (i, s, k, cap) in enumerate(vars_):
        A[widx[i], j] = 1
        A[len(present) + s, j] = 1
        A[len(present) + S + s, j] = cap
    for s in range(S): A[len(present) + S + s, nx + s] = 1
    lb = np.r_[np.full(len(present), -np.inf), np.full(S, -np.inf), need]
    ub = np.r_[np.ones(len(present)), sh.W.astype(float), np.full(S, np.inf)]
    integ = np.r_[np.ones(nx), np.zeros(S)]
    bounds = Bounds(np.zeros(nv), np.r_[np.ones(nx), np.full(S, np.inf)])
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lb, ub), integrality=integ, bounds=bounds,
               options=dict(time_limit=P['time_limit'], mip_rel_gap=P['mip_gap'], disp=False))
    if stats is not None: stats.append((nx, getattr(res, 'status', -1)))
    if res.x is None:
        return sched_rule(sh, t, present, est)
    assign = {}
    for j, (i, s, k, cap) in enumerate(vars_):
        if res.x[j] > 0.5: assign[i] = (s, k)
    cnt = np.bincount([s for s, k in assign.values()], minlength=S)
    for i in present:                       # 未被安排者回本岗位正常作业（不超定员）
        if i in assign: continue
        s = sh.home[i]
        if cnt[s] < sh.W[s]: assign[i] = (s, 0); cnt[s] += 1
    return assign


def warm_assign(sh, t, present):
    """预热期规则排班：本岗位作业，约13.5%人次临时顶岗"""
    assign = {}; cnt = np.zeros(sh.S, int)
    for i in present:
        s = sh.home[i]
        if sh.rng.random() < sh.P['reassign_p']:
            s = int(sh.rng.integers(sh.S))
        if cnt[s] >= sh.W[s]: s = sh.home[i]
        assign[i] = (s, 0); cnt[s] += 1
    return assign


def run(method, seed, overrides=None, return_shop=False):
    """method: fixed / rule / static / ai / ai_notrain / ai_nobal"""
    P = dict(DEFAULT); P.update(overrides or {})
    P.setdefault('fatigue_model', P['fatigue'])
    sh = Shop(P, seed)
    T0, T1 = P['warm_days'], P['eval_days']; model = None; stats = []
    res = dict(D=0.0, met=0.0, defect=0.0, total=0.0, ot=0.0, mae_ai=[], mae_static=[], wk_std=[], ot_day=[])
    week_hours = np.zeros(sh.n)
    for t in range(T0 + T1):
        present = [i for i in range(sh.n) if not sh.absent[t, i]]
        if t < T0:
            assign = warm_assign(sh, t, present)
        else:
            de = t - T0
            if model is None or de % P['retrain_every'] == 0:
                model = GradientBoostingRegressor(n_estimators=P['gb_trees'], learning_rate=P['gb_lr'],
                                                  max_depth=P['gb_depth'], random_state=seed)
                model.fit(np.array(sh.records_X), np.array(sh.records_y))
            X = sh.features(t)
            e_ai = model.predict(X.reshape(-1, 8)).reshape(sh.n, sh.S)
            e_st = sh.static_est(); e_tr = sh.true_expected()
            res['mae_ai'].append(np.abs(e_ai - e_tr).mean()); res['mae_static'].append(np.abs(e_st - e_tr).mean())
            if method == 'fixed': assign = sched_fixed(sh, t, present, e_st)
            elif method == 'rule': assign = sched_rule(sh, t, present, e_st)
            elif method == 'static': assign = sched_milp(sh, t, present, e_st, P, stats)
            else:
                Q = dict(P)
                if method == 'ai_notrain': Q['beta'] = 0.0
                if method == 'ai_nobal': Q['gamma'] = 0.0; Q['c_f'] = 0.0; Q['fatigue_model'] = 1.0
                assign = sched_milp(sh, t, present, e_ai, Q, stats)
        good, tot, defect, hours = sh.step(t, assign)
        if t >= T0:
            res['D'] += sh.D[t].sum(); res['met'] += np.minimum(good, sh.D[t]).sum()
            res['defect'] += defect; res['total'] += tot.sum()
            ot = np.maximum(hours - 8, 0).sum(); res['ot'] += ot; res['ot_day'].append(ot)
            week_hours += hours
            if (t + 1) % P['days_per_week'] == 0:
                res['wk_std'].append(week_hours.std()); week_hours[:] = 0
        sh.end_of_day(t, t - T0 if t >= T0 else -1)
    weeks = T1 / P['days_per_week']
    th = sh.theta
    out = dict(fulfill=100 * res['met'] / res['D'], ot_week=res['ot'] / sh.n / weeks,
               wk_std=float(np.mean(res['wk_std'])), defect=100 * res['defect'] / res['total'],
               mae_ai=float(np.mean(res['mae_ai'])), mae_static=float(np.mean(res['mae_static'])),
               mae_ai_curve=res['mae_ai'], mae_static_curve=res['mae_static'], ot_day=res['ot_day'],
               multi=100 * float(((th >= 0.6).sum(1) >= 2).mean()), min_skilled=int((th >= 0.6).sum(0).min()),
               n_vars=[v for v, _ in stats], status=[s for _, s in stats])
    return (out, sh) if return_shop else out
