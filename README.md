# 固收+ 组合市场风险计量（VaR/ES）与极端情景压力测试引擎 (`cn-fiplus-risk-engine`)

面向**银行理财子 / 公募 / 保险资管中台市场风险管理部**，以及**上海清算所 / 中金所等中央对手方（CCP）保证金风控**场景构建的开源市场风险计量系统。与姊妹项目 [`cn-etf-allocation`](https://github.com/Lyiam-Li/cn-etf-allocation) 共同构成 **「前台多资产配置 + 中台市场风险与清算风控」** 完整作品集。

项目以 **1.00 亿元人民币模拟中国典型「固收+」组合**（60% 关键期限国债现券 + 20% 3Y AAA 信用债 + 20% A 股/红利权益 ETF）为对象，接入 2019–2026 年真实中债收益率曲线与场内 ETF 行情，打通 **SQLite 7 表风控数据中台 → QuantLib 双轨全重定价与 KRD → 7 模型 VaR/ES 与欧拉分解 → 巴塞尔事后检验与 CCP 反顺周期保证金 → 国内极端历史情景与反向压测 → 离线 HTML 交互看板** 全链路。

## 核心亮点

- **真实中国债市与防前视偏差数据中台**：接入 `ak.bond_china_yield` 拉取 2019–2026 中债国债（`CGB`）与 AAA 中短票（`AAA_MTN`）收益率曲线（1,935 个交易日、29,025 条曲线记录），日历对齐严格仅向右前向填充（`ffill`）；编写 4 份 SQL 窗口函数脚本完成每日 Clean P&L、曲线斜率与信用利差、滚动 250 日穿透交通灯及限额预警生成。
- **QuantLib 与零依赖解析双轨定价**：实现零息曲线自举（Bootstrap）与三次样条/对数线性插值；采用 `QuantLib` 与纯 Python 现金流贴现双轨交叉验证（相对价差 `0.0000`），完成组合 **关键利率久期（KRD）精确守恒验证**（$\sum \text{KRD} = 3.5065$ vs 有效久期 `3.5065`）及一阶 Delta / 二阶 Delta-Gamma / 全重定价误差量化。
- **7 类 VaR/ES 模型与精确欧拉分解**：严格无前视偏差（`t` 日预测仅用 `<= t-1` 数据），横向对比 `HS_250`、`BRW_250`、`Param_Normal`、`Param_StudentT`、`GJR-GARCH-EVT`、`MC_Gauss_Copula`、`MC_t_Copula`；实现 MVaR / CVaR / IVaR 欧拉分解（正态残差 `0.0`，97.5% ES 残差 `-5.82e-11`）。
- **手写巴塞尔事后检验与 CCP 反顺周期保证金**：从零实现 `Kupiec POF`、`Christoffersen` 独立性与条件覆盖（CC）、巴塞尔交通灯及 `Acerbi-Szekely` 97.5% ES（$Z_1/Z_2$ + 中心化 Bootstrap）检验；模拟 CCP 在 `MPOR=1/2/3/5` 日下的无缓冲 HS IM vs EMIR Option C 反顺周期（APC）缓冲 IM。
- **零联网离线复现**：内置压缩离线样本库 [`data/sample/risk_sample.db`](data/sample/risk_sample.db)（`3.8 MB`），克隆后无需联网即可一键跑通全链路、6 张图表、Markdown 报告与自包含离线 HTML 看板。

## 系统架构

```mermaid
flowchart LR
    A["AKShare 真实数据<br/>中债国债/AAA中票曲线 + ETF行情"] --> B["M1: SQLite 7表风控数据中台<br/>+ 4份SQL窗口函数脚本"]
    B --> C["M2: 曲线自举与双轨全重定价<br/>QuantLib + 解析校验 / DV01 / CS01 / KRD"]
    C --> D["M3: 7模型 VaR/ES 与欧拉分解<br/>HS / BRW / Norm-t / GARCH-EVT / Copula MC"]
    D --> E["M4: 手写巴塞尔检验 + CCP保证金<br/>Kupiec / Christoffersen / 交通灯 / AS-ES"]
    D --> F["M5: 极端情景与反向压力测试<br/>4大历史危机 + 曲线形变 + 马氏距离反解"]
    E --> G["M6: 离线样本库 risk_sample.db<br/>6张图表 + HTML看板 + 21项pytest"]
    F --> G
```

## 快速复现（零联网离线模式）

```bash
# 1. 安装依赖与可编辑包
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

# 2. 一键离线运行（基于 3.8MB 样本库，实测约 39 秒跑完 M2→M6 全链路与 6 张图表）
fiplus-risk demo --config configs/demo_offline.yaml

# 3. 运行全套 21 项单元测试
pytest -v
```

运行完成后，直接用浏览器打开 `outputs/demo/m6_report/dashboard.html` 或查看 `outputs/demo/m6_report/risk_report.md`。

### 分阶段实盘命令

```bash
fiplus-risk fetch --config configs/default.yaml --use-cache   # 采集/复用缓存并入库 SQLite
fiplus-risk price --config configs/default.yaml               # M2: 日度恒定剩余期限全重定价与 KRD
fiplus-risk var --config configs/default.yaml                 # M3: 7 模型 VaR/ES 与欧拉分解
fiplus-risk backtest --config configs/default.yaml            # M4: 巴塞尔检验、CCP 保证金与预警回填
fiplus-risk stress --config configs/default.yaml              # M5: 历史/假设/反向压力测试
fiplus-risk check-sql --config configs/default.yaml           # 导出 4 份 SQL 窗口函数核验结果
fiplus-risk report --config configs/default.yaml --copy-assets # M6: 图表、研报与离线 HTML 看板
fiplus-risk build-sample --config configs/default.yaml        # 导出压缩离线样本库
```

## 模拟 1 亿元「固收+」组合构成

| 资产大类 | 代码 | 标的说明 | 权重 | 初始市值（万元） | 估值方式 |
| :--- | :--- | :--- | ---: | ---: | :--- |
| 利率债现券 | `CGB_1Y` | 1年期国债现券（基准平价） | 10% | 1,000 | QuantLib / 解析双轨全重定价 |
| 利率债现券 | `CGB_3Y` | 3年期国债现券（基准平价） | 15% | 1,500 | QuantLib / 解析双轨全重定价 |
| 利率债现券 | `CGB_5Y` | 5年期国债现券（基准平价） | 20% | 2,000 | QuantLib / 解析双轨全重定价 |
| 利率债现券 | `CGB_10Y` | 10年期国债现券（基准平价） | 15% | 1,500 | QuantLib / 解析双轨全重定价 |
| 信用债资产 | `CRED_AAA_3Y` | 3年期 AAA 中短票信用债 | 20% | 2,000 | 无风险曲线 + AAA 3Y 信用利差全重定价 |
| A 股宽基 | `510300` | 华泰柏瑞沪深 300 ETF | 12% | 1,200 | 后复权全收益逐日盯市 |
| A 股红利 | `510880` | 华泰柏瑞上证红利 ETF | 8% | 800 | 后复权全收益逐日盯市 |

> 估值口径采用巴塞尔 FRTB 规范的 **恒定剩余期限假设损益（Constant-Maturity Clean P&L）**，消除长周期 Pull-to-Par 久期衰减造成的历史波动率不可比问题。

## 核心实证结果（样本外 `2020-01-10` → `2026-12-23`，共 `1,685` 个交易日）

### 1. 99% VaR 巴塞尔事后检验与 97.5% ES Acerbi-Szekely 检验

| 模型 | 99% 穿透次数 | 实际穿透率 | Kupiec p 值 | CC 联合 p 值 | 最新250日交通灯（乘数 `k`） | 97.5% ES `Z2`（p 值） |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| `GARCH_EVT` | **16** | **0.950%** | **0.8338** | **0.3315** | **GREEN（3次，`k=3.00`）** | **-0.0805（0.3415）** |
| `HS_250` | 19 | 1.128% | 0.6059 | 0.7048 | GREEN（3次，`k=3.00`） | -0.1462（0.2125） |
| `Param_StudentT` | 21 | 1.246% | 0.3278 | 0.4752 | YELLOW（5次，`k=3.40`） | -0.2719（0.0855） |
| `BRW_250` | 24 | 1.424% | 0.0998 | 0.1673 | GREEN（3次，`k=3.00`） | -0.3837（0.0560） |
| `MC_t_Copula` | 27 | 1.602% | 0.0223 | 0.0554 | YELLOW（6次，`k=3.50`） | -0.3746（0.0510） |
| `Param_Normal` | 27 | 1.602% | 0.0223 | 0.0554 | YELLOW（6次，`k=3.50`） | -0.3776（**0.0470 拒绝**） |
| `MC_Gauss_Copula` | 29 | 1.721% | 0.0070 | 0.0158 | YELLOW（6次，`k=3.50`） | -0.4055（**0.0400 拒绝**） |

- **核心发现**：`GARCH_EVT` 是唯一在全部 1,685 个样本外交易日中**始终保持巴塞尔绿区**的模型，且 `Param_Normal` 与 `MC_Gauss_Copula` 在 99% Kupiec 和 97.5% ES Acerbi-Szekely 检验下均被显著拒绝（5% 显著性水平），实证凸显厚尾与动态波动率建模在真实中国市场中的必要性。
- **欧拉风险分解反差**：名义权重仅 `20%` 的权益底仓贡献了 `97.88%` 的 99% VaR（`510300`: `70.84%`, `510880`: `27.04%`）与 `99.20%` 的 97.5% ES 尾部风险，组合分散化收益达 `19.21 万元`（`33.3%`）。

### 2. 模拟 CCP 动态初始保证金（`MPOR=2` 日）

| 指标 | 无缓冲 HS 99% IM | APC 缓冲 IM（75% 当期 + 25% 历史压力底） | 改善幅度 |
| :--- | ---: | ---: | :--- |
| 覆盖率 | 98.52%（穿透 25 次） | **98.93%**（穿透 18 次） | 穿透减少 28.0% |
| 峰谷比（顺周期性） | 2.32x | **1.75x** | **下降 24.8%** |
| 30日最大保证金跳跃 | 49.59% | **30.76%** | **平滑 38.0%** |

### 3. 四大真实历史极端情景全重定价回放（单位：万元 / 1亿元本金）

| 情景 | 区间 | 10Y 国债变动 | AAA 3Y 利差变动 | 利率债损益 | 信用债损益 | 权益 ETF 损益 | 合计损益 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2020 疫情冲击 | `2020-02-03`→`2020-03-23` | -19.16 bp | +1.46 bp | +50.70 | +10.41 | -87.29 | **-26.18（-0.26%）** |
| 2022 全球紧缩 | `2022-01-04`→`2022-04-26` | +4.05 bp | +10.12 bp | +1.17 | -3.81 | -297.44 | **-300.08（-3.00%）** |
| 2022.11 理财赎回潮 | `2022-11-01`→`2022-12-14` | +20.26 bp | **+70.22 bp** | -66.39 | -56.36 | +161.90 | **+39.15（+0.39%）** |
| 2024.09 股债切换 | `2024-09-24`→`2024-10-08` | +12.00 bp | +21.46 bp | -36.01 | -19.51 | +415.99 | **+360.48（+3.60%）** |

- **反向压力测试**（最新曲线基准）：击穿 `-3.0%`（-300万）需单因子平行上移 `+87.88 bp` 或权益跌 `-15.00%`（马氏距离最小联合冲击：利率 `+10.71 bp` + 权益 `-13.15%`，反解误差 `0.00 bp`）；击穿 `-5.0%`（-500万）需利率 `+149.20 bp` 或权益 `-25.00%`。

### 关键图表预览

![中债曲线与信用利差](docs/assets/01_curve_and_credit_spread.png)

![KRD 与泰勒近似误差](docs/assets/02_krd_and_reval_error.png)

![VaR/ES 回测与巴塞尔交通灯](docs/assets/03_var_es_backtest_breaches.png)

![资金权重 vs 欧拉风险贡献](docs/assets/04_risk_decomposition_euler.png)

![CCP 保证金与反顺周期平滑](docs/assets/05_ccp_margin_and_procyclicality.png)

![极端历史情景与反向压力测试](docs/assets/06_stress_and_reverse_stress.png)

## 里程碑清单

- [x] **M1**：SQLite 7 表风控数据中台、2019–2026 真实中债曲线/信用利差/ETF 采集与 4 份 SQL 窗口函数脚本
- [x] **M2**：曲线自举与插值、`QuantLib` + 解析双轨全重定价、DV01/CS01/Convexity/KRD 守恒与泰勒误差对比
- [x] **M3**：7 类 VaR/ES 计量模型（严格防前视偏差）与欧拉风险分解（MVaR/CVaR/IVaR）
- [x] **M4**：手写巴塞尔事后检验（Kupiec / Christoffersen / 交通灯 / Acerbi-Szekely ES）与 CCP 反顺周期保证金
- [x] **M5**：国内 4 大极端历史情景回放、7 项曲线形变/联合危机假设冲击与马氏距离反向压力测试
- [x] **M6**：`3.8 MB` 离线样本库、自包含 HTML 交互看板、6 张高清图表与 21 项 `pytest` 单元测试全通过

## 开源协议

本项目基于 [MIT License](LICENSE) 开源，作者：李尧。
