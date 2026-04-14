已按你最新 `code/improve.md` 重新提升代码，并把“其他实验图”也统一成**基准算法全名**命名。

这次已完成：

- 更新 `code/run_experiments.py` 中各实验图的图例显示名，统一为：
  - `Proposed: HMFG (K=K*(N))`
  - `B1: G-prox PDHG (K=1)`
  - `B2: SMFG (K=1+pricing)`
  - `B3: HMF-MARL (K=2)`
  - `B4: MTMF-MARL (K=3/K=5)`
- 覆盖范围包括你新增通信图与原有对比图（如 Fig.4、Fig.6、Fig.10、Fig.11 等）。
- 已全量重跑并输出到原位置：
  - `code/results/figures/`
  - `code/results/ieee_figures_meta.json`
- 无 linter 报错。

如果你希望，我可以再把 `fig3` 的图例文本也做成和其它图完全同一模板（目前已是全名，但格式中含参考编号 `[3][4][5][6]`）。