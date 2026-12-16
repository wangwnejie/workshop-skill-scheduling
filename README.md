# 制造车间人员技能管理与智能排班仿真

论文《基于人工智能的制造车间人员技能管理与智能排班系统设计》（王文杰，徐义航）的配套代码与数据。

## 文件说明

| 文件 | 内容 |
|---|---|
| `shopsim.py` | 车间仿真环境（式(6)学习—遗忘模型、需求与缺勤生成）、有效效率计算（式(1)）、梯度提升技能估计（式(2)）、日排班混合整数规划（式(3)~(5)，HiGHS求解），以及固定岗位、规则排班两种对比方法 |
| `run_all.py` | 运行论文全部实验：主实验（表2、图2）、消融实验（表3）、鲁棒性分析（图3）、参数敏感性分析（表4） |
| `make_tables.py` | 由实验结果汇总论文表2~表4中的数值 |
| `make_figs.py` | 由实验结果绘制论文图2、图3 |
| `export_data.py` | 导出主实验（本文方法，种子1~8）生成的全部报工记录 |
| `results_all.json` | 本文运行得到的全部234个实验结果，合并为一个JSON文件（键为实验名，含逐日技能估计误差和加班工时） |
| `reports_seed1~8.csv`、`stations_seed1~8.csv` | 主实验8个随机种子下仿真生成的全部报工记录（reports_seed*.csv，每行一条：天、员工、工位、工时、产量、不良数、真实技能、8维特征、有效效率标签）及工位参数（stations_seed*.csv） |

## 运行环境

Python 3.10及以上，依赖见 `requirements.txt`：

```
pip install -r requirements.txt
```

## 复现

```
python run_all.py out        # 全部实验，结果写入 out/，已存在的结果自动跳过
python make_tables.py out    # 打印论文表2~表4的数值
python make_figs.py out      # 绘制图2、图3
python export_data.py data   # 重新导出报工数据到 data/ 文件夹
```

单个实验示例：

```python
import shopsim
r = shopsim.run('ai', seed=1)            # 本文方法；可选 fixed / rule / static / ai_notrain / ai_nobal
print(r['fulfill'], r['ot_week'], r['wk_std'], r['mae_ai'])
r = shopsim.run('ai', 1, {'eta': 0.08})  # 修改任一参数，参数名见 shopsim.DEFAULT
```

全部实验在2核普通计算机上约需40 min。也可直接用已有结果：python make_tables.py results_all.json，python make_figs.py results_all.json。所有随机过程由种子控制，同一种子下各方法面对相同的需求与缺勤序列。

## 主要参数（shopsim.DEFAULT）

| 参数 | 默认值 | 含义 |
|---|---|---|
| eta | 0.05 | 学习率η |
| lam | 0.004 | 遗忘率λ（/d） |
| cross_rate | 0.3 | 同类工位联动学习比例（交叉培训学习速率） |
| kappa | 0.85 | 加班时段效率折算系数κ |
| fatigue | 0.96 | 前一天加班后次日效率系数（仿真环境） |
| fatigue_model | 同fatigue | 排班模型中使用的疲劳系数φ |
| demand_factor | 1.2 | 需求系数 |
| absence | 0.05 | 缺勤率 |
| gb_trees / gb_lr / gb_depth | 200 / 0.08 / 3 | 梯度提升树参数 |
| c_ot / gamma / c_f / beta / C_star | 0.35 / 0.02 / 0.3 / 0.6 / 6 | 式(5)成本参数 |
| time_limit / mip_gap | 15 s / 0.2% | HiGHS求解设置 |
