# ToolGuard — tool-call reliability middleware for LLM agents

ToolGuard 是一个夹在 Agent 与工具之间的中间件：**采集每次工具调用 → 分类失败 → 从真实失败轨迹中学习修复策略 → 运行时修复并记录指标**。它不训练模型、不改工具实现，只做工具层的确定性修复，因此可解释、低成本、易部署。

> **外部审阅请从 [REVIEW.md](REVIEW.md) 开始**：它给出不依赖作者自述的核验路径、每个 claim → artifact → 复核命令、已知局限与审阅 checklist。

当前版本有三层证据：

1. **离线真实数据评测**：在 **30,120 次记录调用（7,636 条解析 trace 展开；764 个唯一 query、2,303 个唯一 (query, tool) 组合）/ 1,033 次真实失败**（StableToolBench 公开基线轨迹，Apache-2.0）上验证修复策略，并重点做了**跨任务泛化**；修复提议现在按“提议修复 / 被 schema 拒绝 / 通过”的漏斗统计（完整结构校验：类型、必填/多余参数、enum、format、数值范围）；
2. **live 端到端 A/B**：真实 DeepSeek agent + 真实免 key 公开 API，从 27 个短任务到 **31 个多步依赖任务（V4：V3 任务池 + HN 契约修正，2026-11-25）**；V2 把交互预算做成**三档扫描 + 重复**，给出成功-预算曲线、Wilson CI 与配对检验；第四轮再把同一协议**复制到 3 个模型**（qwen3.8-flash / DeepSeek-V4.1-Flash / qwen4-max）；比较类任务的答案校验改为**关系断言**（见下文）；
3. **真实 MCP 集成**：同一套中间件不改一行，接到**两个真实 stdio MCP server** 上，覆盖多 server 路由、server 进程真实崩溃重连、catalog drift 未知工具重解析。

## 结果（离线确定性评测）

> **2026-11-24 证据链修复轮 + 2026-11-25 schema 索引保真度修复**：修复提议按**两层证据**统计：
> **第一层（schema-valid）**：通过完整结构校验（类型、必填/多余参数、enum、format、数值范围；声明类型 coercion 先做一次、单独计数）。
> **第二层（value-verified）**：schema 不通过的提议，只有当它与**同一 task/function 的逐字真实成功调用**完全一致时才计入（经验证据，单独报告，绝不并入 schema 合法率）。
> `accepted = schema-valid + value-verified`；`schema_valid_rate = schema-valid / 提议数`。
> **2026-11-25 起 schema 索引本身按记录证据修正**（见下方“schema 索引保真度”）：上游 `api_list` 与记录中真实成功调用矛盾时，用 >=3 个成功值、>=90% 一致性的证据做**类型修正**；空参数列表同样要满足 **>=3 个成功值、>=90% 一致**才回填为可选参数。每处修正都计入 `dataset.schema_index` / `protocol.schema_fidelity`（参数回填完整记录，不截断）。

| 协议 | 可评估失败 | 提议修复 | schema 通过（含 coercion） | schema 拒绝失败 | value-verified | **accepted 覆盖** | value agreement（可验证中） | 缓存验证 |
|---|---|---|---|---|---|---|---|---|
| **LOMO（固定三模型训练 universe 内留一）** | 969 | 583 | **519（89.0%；131 条 coercion）** | 64 | 38 | **557/969 = 57.5%** | 127/276 = 46.0% | 48 恢复 / 0 反例 / 509 miss（48/557=8.6%） |
| cross-model（3→2 模型） | 277 | 173 | **142（82.1%；24 条 coercion）** | 31 | 30 | **172/277 = 62.1%** | 79/148 = 53.4% | 15 恢复 / 157 miss |
| **cross-group（跨任务集，未见任务）** | 76 | 57 | **57（100%；30 条 coercion）** | 0 | 0 | **57/76 = 75.0%** | **27/38 = 71.1%** | 全部 cache miss |

**如何读这张表（关键）**：
- **schema 索引保真度修复（2026-11-25，新增）**：上游 `api_list` 是 agent 可见声明，但可被记录证伪。新做的确定式修正共 **4 处类型修正 + 7 个回填参数**：
  - `new_titles_for_watchmode` 的 `start_date`/`end_date`：api_list 声明 **NUMBER**，但记录中 11/11 次真实成功调用都用 ISO 日期字符串 → 修正为 **STRING**；
  - `retrieve_data_for_instant_cameroon_news.page`、`users_for_reqres.page`：api_list 声明 STRING，3/3、4/4 次成功调用用整数 → 修正为 **INTEGER**；
  - 7 个在 api_list 中参数列表为空、且有足够成功调用证据的函数，按成功调用回填可选参数（`get_trending_for_url_content_extractor.category` 9 次 /`.region` 4 次、`get_messages_for_tmail.authorization` 5 次、`get_countries_for_seventraderapi.x_apisports_key` 26 次、`getwebsitesscreenshot_for_images_infos_api1.url` 9 次 /`.fullpage` 3 次、`search_jokes_by_anime_name_for_anime_jokes.anime_name` 3 次）。<3 个成功样本的候选（含 `getsponsorships_for_diablo4_smartable` 的 `error`/`response` 伪参数）**不回填**；完整回填清单见 `param_additions`，不是只列前 10 个；
  - 规则是保守的：需要 **≥3 个成功样本、≥90% 一致性**（类型修正与参数回填同一证据门槛）、只做 number/integer↔string 这类**不相容**标量修正；**不做 integer↔number 拓宽**、**不改 required 列表**；每一条修正连同证据样本数写入 artifact（`dataset.schema_index.fidelity_repair.type_correction_examples` / `param_additions`、`protocol.schema_fidelity`）。
- **修复后的口径变化（同一 engine、同一数据，仅 schema 索引不同）**：LOMO accepted **557/969 = 57.5%**（修复前 531 = 54.8%）、schema 合法率 **89.0%**（修复前 81.0%）、coercion **131**（修复前 150）、value-verified **38**（修复前 59）、schema 拒绝失败 **64**（修复前 111）；cross-model accepted **172/277 = 62.1%**（前 59.6%）、schema 合法率 82.1%（前 71.1%）；cross-group accepted 仍 57/76=75%，但 **57 条现在全部直接通过声明 schema**（date 参数类型修正后，之前靠 value-verified 的 27 条文本抽取变成 schema-valid）。
- **cross-group 的 schema 合法率现在是 100%**：这不是构造性口径，而是因为该协议里唯一证伪的声明缺陷（watchmode 日期参数类型）已被记录证据修正；value-verified 层因此从 27 降为 0（同一批修复升级为 schema-valid），accepted 覆盖不变。
- **LOMO 协议诚实性（P1-6）**：主数字**不是**真正的五模型 leave-one-model-out。训练 universe 固定为 chatgpt / toolllama / gpt-3.5-turbo-1106：留出这三者之一时只用另外两个训练；留出 gpt-4-0613 / gpt-4-turbo-preview 时用全部三个训练——**两个 gpt-4 家族从不进入训练**。`metrics.json` 的 `protocol.lomo` 已如实写明。真 LOMO 敏感性（每个 fold 用其余四个家族训练）：**578/969 = 59.7%**（`results.lomo_sensitivity_exclude_fold`）。

**规则类别（两层证据口径，cross-model / cross-group）**：

| 规则 | cross-model | cross-group | 说明 |
|---|---|---|---|
| 任务文本抽取（学习得到） | 12 accepted（**全部 schema-valid**，12/12 值一致） | 27 accepted（**全部 schema-valid**，27/27 值一致） | 日期/年份/关键词抽取；schema 修正后不再需要 value-verified 层 |
| 经验记忆重放 | 94 accepted（64 schema-valid + 30 value-verified；67/85 值一致） | — | 同任务、其他模型跑成功过 |
| 学习式参数众数 | 10 accepted（schema-valid） | — | 同函数的成功参数分布 |
| schema 默认值补全 | 46 accepted（schema-valid，未验证提议） | 30 accepted（schema-valid，未验证提议） | 错误未给参数名时的启发式 |
| 必填参数默认填充 | 10 accepted（schema-valid） | — | 从 schema example/default 补必填 |

**其他离线口径**：
- `dataset.real_failures=1,033` 与主表 `evaluable_failures=969` 相差 **64 = 30 条 raw arguments + 34 条 tool not in schemas**（这些失败在 `dataset.real_failures` 内、但不进入修复分母）；`metrics.json` 的 `results.skipped_no_schema*` 逐项解释（P1-5）。
- 数据解析：**7,636 条 trace、30,120 次记录调用（764 个唯一 query、2,303 个唯一 (query, tool)、1,522 个工具）**；解析器对 **20 条** observation 无法解析、按成功处理（0.07%，`dataset.unparseable_observations_treated_as_success`）。
- 缓存口径：`cache_verified_recovered=48 / cache_miss=509`，分母是 557 条 accepted 修复（8.6%）；正文里的 51.6% 是**参考解输入的缓存覆盖率**，两个分母不要混用（P1-4）。
- 产物由 `scripts/build_metrics_artifact.py` 从被解析 records + `eval_toolguard_rules.py` 输出**确定性重建**，不再手工维护（P1-3）；schema 索引修正也在同一生成器内完成并留痕；复现链见下文“产物与复现溯源”。

## Live 端到端 demo（真实公开 API + 真实 DeepSeek agent）

四轮递进验证：前三轮使用真实 DeepSeek `deepseek-v4-flash` agent，第四轮换成 3 个模型（qwen3.8-flash / DeepSeek-V4.1-Flash / qwen4-max）；全程真实免 key 公开 API、程序化答案校验（**无 LLM judge**）。比较类答案的判定已从“候选名出现”升级为**关系断言**（winner 必须与数值排序一致、否定词处理、million 等单位归一；见下）。A/B 的故障/崩溃/漂移是确定性注入（保证可复现）；另有独立的**真实线上故障 trace** 证据（2026-11-25 新增，见“真实线上故障 trace”一节），二者互补。DeepSeek 或公开 API 不可用时 demo 停止报错，**不会回退离线/mock**。

### 第一轮：27 个短任务 / 6 个 API（可靠性与成本口径）

6 个真实公开 API（World Bank、PyPI、Open-Meteo、Hacker News、GitHub、汇率），27 个可自动校验任务，middleware on/off 配对 A/B。故障注入 = 每个逻辑调用的首次尝试可能被注入 timeout/rate-limit，模拟离线分析里发现的瞬态失败类。

| 条件 | 任务成功 | 工具调用失败 | 工具调用数 | 轮数 | tokens |
|---|---|---|---|---|---|
| normal（6 轮预算）baseline | 27/27 | 14 | 44 | 68 | 57,042 |
| normal guard | **27/27** | **1**（-93%） | 31（-30%） | 55（-19%） | **44,217（-22.5%）** |
| stress（4 轮预算 + 更高故障率）baseline | 25/27 | 20 | 48 | 71 | 59,409 |
| stress guard | **26/27**（McNemar p=1.0） | **4**（-80%） | 33（-31%） | 57（-20%） | **46,295（-22.1%）** |

**诚实结论**：27 个任务对 baseline 太容易（normal 双方 27/27），所以这一轮**任务成功率没有显著提升**；价值体现在工具失败 **-80%~-93%**、tokens **-22%**、轮数 **-19%~-20%**。这是“可靠性与成本”结果，不是任务成功率结果。artifact：[`benchmarks/toolguard/live_demo.json`](benchmarks/toolguard/live_demo.json)。

### 第二轮：多步依赖任务 × 预算扫描 × 重复（任务成功率口径）

#### 为什么从 V1 重做（自我批评）

V1（20 任务 / 单预算 / 单次运行）的问题：①任务量和重复不足，只有点估计没有方差；②单预算恰好卡在“无故障需求 +1 轮”，容易被质疑“把预算调到让 baseline 死”；③单模型、指标面窄。V2 把**预算公开成实验变量**并加重复：

- 任务池 20 → **32**（V2）→ **31**（V3，任务集修订见本节末；V4 沿用 31 任务只修 HN 契约）；
- **预算扫描**：每任务测 `clean+1` / `clean+4` / `10` 三档（clean = 无故障 calibration 轮数），得到**成功-预算曲线**；
- **重复**：紧预算 `clean+1` 用 3 个故障 seed（93 格/臂），其余各 1 个 seed（31 格/臂）；报告 Wilson 95% CI 与配对 McNemar（按 task×repeat 配对）；
- 故障注入同 V1（每个逻辑调用前 2 次尝试失败，确定性），单模型 `deepseek-v4-flash`（决策：不加模型轴，预算用于重复）；
- V4 共 **310 格**（3 预算档 × 2 臂 × 31 任务 + 重复），墙钟 1,278s，2 个 worker；预算锚点复用 V3 calibration（逐任务无故障轮数相同），因此 V3→V4 仅 HN schema 不同。

#### 结果（V4 当前主口径：HN 契约修正后，2026-11-25）

> **V4 = V3 任务池 + HN schema 修正**：按 2026-11-25 评审决定，主口径不再注入 `get_hn_item` 的合成“schema 声明 string / 后端要求 integer”类型不一致；其它任务、故障 seed、预算锚定（复用 V3 calibration 的逐任务 fault-free 轮数，mean budget 与 V3 相同）完全不变，因此 V3→V4 只改了这一件事。V3 drift 版保留为目的明确的“契约修复能力演示”（见下）。

| 预算条件 | 平均预算 | baseline 成功 | guard 成功 | 配对 McNemar | turns/格 (b→g) | tokens (b→g) | agent 可见工具错误 (b→g) |
|---|---|---|---|---|---|---|---|
| **clean+1** | 5.06 | **59/93 (63.4%, CI 53.3–72.5%)** | **93/93 (100%, CI 96.0–100%)** | **p=1.16e-10** | 4.38→3.07 | 629,744→420,019（**-33.3%**） | **216→0** |
| clean+4 | 8.06 | 31/31 (100%) | 31/31 (100%) | p=1.0 (n.s.) | 4.90→3.13 | 246,194→143,466（-41.7%） | 75→0 |
| 10 | 10.0 | 31/31 (100%) | 30/31 (96.8%) | p=1.0 (n.s.) | 4.97→3.00 | 248,333→137,369（-44.7%） | 75→0 |

**成功-预算曲线**：baseline **63.4% → 100% → 100%**，guard **100% → 100% → 96.8%**，turns/tokens 基本不随预算变化。clean+1 的 34 个 baseline 失败**全部是 `no_answer`（预算耗尽）**且全部被 guard 在同轮内救回（McNemar 配对：`guard_only=34`、`baseline_only=0`）；guard 在 10 轮有 1 个 `format_miss`（GDP 比值答案格式问题，与 V3 是同一个**非 HN** 单元格，不是中间件失败）。预算越低 baseline 越差、guard 不变；预算充足时成功率持平，guard 成本优势更大（tokens -33%~-45%）。

其他发现：
- **HN 契约修复的直接效果**：HN 子集 baseline clean+1 **2/12 → 12/12**（clean+4 1/4→4/4、10 轮 3/4→4/4）；V4 整体 clean+1 比 V3 多 **+8 格**（HN +10，非 HN 独立复跑波动 -2），差距从 42 格降到 **34 格**，且这 34 格**全部来自真实瞬态故障修复**，不再混入合成契约 bug；
- 全 V4 运行注入 **747 个瞬态故障 epoch**：baseline 臂 **365 个**（agent 可见工具错误 366）、guard 臂 **382 个**（全部被中间件轮内吸收，**agent 可见工具错误 0**），guard 记录 **191 次**轮内恢复；数字全部可由 records 的 `faults_injected`/`guard_recoveries` 重算；
- guard 重试退避总开销 **28.65s / 155 格 ≈ 185ms/格**（可忽略）；
- V4 主口径下 **schema coercion 事件为 0**（没有合成类型不匹配）；V3 的 HN coercion 演示保留在历史 artifact 中；
- V2 还修掉了 V1 从轨迹里发现的缺陷：修复后的调用若再遇瞬态故障，现在会在同一个 call 内继续重试（`error_hint_coercion+transient_retry`，commit `13af709`）。

artifact：[`benchmarks/toolguard/live_demo_hard_v4.json`](benchmarks/toolguard/live_demo_hard_v4.json)（310 格逐格记录、calibration（复用 V3 锚点）、逐条修复事件、Wilson CI、预算曲线、失败模式与局限）。V2 的 32 任务 artifact（`live_demo_hard_v2.json`，commit `43c4e89`）保留为演进记录。

> **V3 任务集/验证器修订**：①HN `karma` 是**直播可变 ground truth**（同一作者 karma 在一小时内 112→161），V3 用同样两工具链把 3 个 karma 任务换成**不可变**的“账号创建年份”任务，任务池 32 → **31**；②验证器的数字解析修复了 Unicode 负号（模型常写 “−3.4” 而不是 “-3.4”，旧验证器会解析成正数并误判正确答案为失败）；③多模型评测在每个模型块前重建 ground truth，把漂移窗口压到单模型块；④V4 沿用 V3 的 31 任务池，只修 HN 契约。V2 的 32 任务数字由 commit `43c4e89` 的代码产生，保留为历史。

#### 历史对照：V3（HN schema drift，保留为“契约修复能力演示”）

V3 主口径故意让 `get_hn_item` 的 agent-visible schema 声明 `story_id: string` 而后端要求 `int`，用来演示中间件如何用 backend error-hint coercion 修好工具契约错误。**该版本已不再是主口径**，仅作为针对性能力演示保留：

| 预算条件 | baseline 成功 | guard 成功 | 配对 McNemar | turns/格 (b→g) | tokens (b→g) | agent 可见工具错误 (b→g) |
|---|---|---|---|---|---|---|
| clean+1 | 51/93 (54.8%) | 93/93 (100%) | p=4.55e-13 | 4.52→3.07 | 660,703→419,964（-36.4%） | 263→5 |
| clean+4 | 28/31 (90.3%) | 31/31 (100%) | p=0.25 | 5.45→3.07 | 282,878→140,551（-50.3%） | 100→0 |
| 10 | 30/31 (96.8%) | 30/31 (96.8%) | p=1.0 | 5.45→2.94 | 281,229→133,991（-52.4%） | 91→0 |

- V3 的 42 格 clean+1 差距中 **10 格（23.8%）** 来自合成契约 bug（HN 子集 baseline 2/12，guard 用 coercion 达 12/12）；另有 1 格来自 10 轮下的非 HN 格式问题。V4 修正后这 10 格消失；
- 该 artifact 仍是“后端错误提示→类型修复”这条能力的**真实证据**（coercion 也出现在离线数据中：LOMO / cross-model / cross-group 分别为 131 / 24 / 30 条），只是不再计入主 headline。artifact：[`benchmarks/toolguard/live_demo_hard_v3.json`](benchmarks/toolguard/live_demo_hard_v3.json)。

#### HN schema drift：归因实验（促成 V4 修复，2026-11-24 新增，回应 P1-1）

为在修与不修之间做决定，先做了**一致 schema 对照**：只把 `get_hn_item.story_id` 改成 integer（其余任务、seed、**沿用 V3 calibration 的同一预算锚点**），跑 clean+1 × 31 任务 × 3 repeats × 2 臂 = **186 格**。

| 运行 | baseline clean+1 | 其中 HN 子集 | 非 HN 子集 | guard clean+1 |
|---|---|---|---|---|
| V3（schema 故意不一致） | 51/93（54.8%） | **2/12** | 49/81（60.5%） | 93/93（HN 12/12，非 HN 81/81） |
| 一致 schema 对照（186 格） | **61/93（65.6%）** | **12/12** | 49/81（60.5%，与 V3 聚合相同；6 格双向波动、净 0） | 93/93（HN 12/12，非 HN 81/81） |
| **V4 主口径（完整 310 格，重新独立跑）** | **59/93（63.4%）** | **12/12** | 47/81（58.0%） | 93/93 |

- **因果归因**：对照实验的 HN 子集 2/12→12/12（+10），非 HN 聚合保持 49/81（6 个重复格为独立 LLM 采样的双向波动、净 0）⇒ +10 的净差异来自 HN 契约缺陷；V4 完整重跑中非 HN 有 ±2 格独立波动（LLM 采样导致调用序列变化），因此 headline 用 V4 的 59/93；
- 成本：对照 **$0.18 / 658s / 186 格**；V4 完整重跑 **$0.31 / 1278s / 310 格**（DeepSeek 价格）。artifact：[`benchmarks/toolguard/live_demo_hard_v3_hnconsistent.json`](benchmarks/toolguard/live_demo_hard_v3_hnconsistent.json)；
- 多模型 **V4 已做同样的契约修正**（不是“仍是 V3 时代 drift schema”）：`live_demo_multimodel_v4.json` 三个模型都使用一致 integer `story_id` schema，HN 子集 baseline clean+1 **1/8→8/8**（三个模型）；V3 多模型 artifact 仅保留为 drift 能力演示（见第四轮）。

### 第三轮：真实 MCP 双 server + transport 崩溃 + catalog drift（产品化口径）

V2 的 MCP 验证从“同一中间件在 MCP 上也能重试”升级为**部署/传输层容错**：

- **双 MCP stdio server**：`--group worldbank` 与 `--group market` 两个独立进程，客户端 adapter 合并工具表并按工具路由（真实多 server 部署形态）；
- **真实 transport 故障**：worldbank server 进程在第 2 次调用时 `os._exit(17)` 硬崩溃，stdio session 真实断链；adapter 在下一个调用时重连新进程，中间件把断链当作可重试的 `request_error` 在同一 agent 轮内重试；
- **catalog drift / 未知工具**：客户端广告旧名字 `fetch_exchange_rate`，server 实际注册的是 `get_exchange_rate`；调用得到 MCP unknown-tool 错误后，中间件用离线验证过的**函数名相似度规则（≥0.55）**在真实工具表上解析并重路由；
- server 侧瞬时故障 epoch 照旧；16 个多步任务、预算扫描 `clean+1` / `clean+4`、`clean+1` 两 repeat（96 格），每格**全新两个 server 进程**；模型 `deepseek-v4-flash`。

**V2（历史协议，budget 用 guard 校准）**：

| 预算条件 | baseline 成功 | guard 成功 | 配对 McNemar | turns/格 (b→g) | tokens (b→g) | agent 可见工具错误 (b→g) |
|---|---|---|---|---|---|---|
| **clean+1** | **11/32 (34.4%, CI 20.4–51.7%)** | **32/32 (100%, CI 89.3–100%)** | **p=9.54e-07** | 4.56→3.25 | 205,600→134,998 | **115→4** |
| clean+4 | 14/16 (87.5%) | 16/16 (100%) | p=0.5 (n.s.) | 5.81→3.13 | 138,002→63,679 | 63→1 |

**V3（2026-11-24 修正，P1-2：baseline/guard 分开校准、预算锚定 baseline fault-free 轮数）**：

- 校准两臂各测一次：guard **16/16** 无故障成功；baseline **14/16**——两个 FX 任务在无中间件时连 fault-free 都过不了（catalog drift 别名只有中间件能解析），这两个任务的预算按 baseline 的 7/3 轮锚定；其余任务两臂 turns 基本相同；
- clean+1 预算略大于 V2（按 baseline 轮数锚定，fx 任务预算 3→8），因此 baseline 从 11/32 变为 **13/32（40.6%）**——这是**更公平**的预算，不是守卫变弱；guard 仍 **32/32（100%）**，McNemar **p=3.81e-06**；
- clean+4：baseline 14/16（87.5%）vs guard 16/16（100%，p=0.5）；tokens 224,875→132,376（clean+1，**-41%**）、138,565→63,467（clean+4，-54%）；agent 可见工具错误 clean+1 **131→4**；
- 真实崩溃/重连 55 次（两臂合计；每格 0–2 次），全部被中间件在同一 agent 轮内吸收；guard 修复规则：`transient_retry` 77、`function_name_resolution` 9（+6 叠加）——与 V2 相同，说明 adapter 不改中间件逻辑；
- 成本 **$0.098 / 667s / 96 格**（含两臂校准 32 次 fault-free 运行）；
- 结论：修正预算不对称后，guard 相对 baseline 的优势仍然成立（clean+1 **+59.4pp**，V2 口径 +65.6pp；差距主要是 baseline 在 fx 任务上获得了更多预算），且 guard 在两种锚点下都是 100%。

- 传输无关性验证：`ToolGuard` 本体一行未改，新增的是 `MCPBridge`（含重连）/`MCPMultiBackend`（多 server 路由 + 未注册别名）adapter；
- 测试：MCP SDK 内存 transport 集成测试覆盖 schema 转换、`isError`→taxonomy、参数修复、transient 重试、双 server 路由、catalog drift 解析；toolguard 测试 **153 passed**（全仓 **462 passed**，0 failed/0 error；此前记录的 Windows 临时目录 ACL 环境错误在当前完全权限运行下未再出现）。2026-12-06 在线服务增量后全仓为 **515 passed**（153 toolguard 子集不变）；2026-12-08 生产化补丁后全仓为 **544 passed**（81 服务测试）。

artifact：V2 [`benchmarks/toolguard/mcp_demo_v2.json`](benchmarks/toolguard/mcp_demo_v2.json)（历史协议），V3 [`benchmarks/toolguard/mcp_demo_v3.json`](benchmarks/toolguard/mcp_demo_v3.json)（当前主口径；`experiment=ToolGuard_mcp_multiserver_live_ab_v3_baseline_anchor`、`protocol.budget_anchor=baseline`；本轮用 `--from-records` 从 checkpoint 重建生成元数据，records/aggregate 未变）。

> V1 的窄口径 artifact 保留作为演进记录：`live_demo_hard.json`（20 任务单预算，commit `02ac71a`）、`mcp_demo.json`（10 任务单 server，commit `b1d7609`）；对外口径以 V3 为准。

### 第四轮：多模型复制（3 个模型 × 同一协议，回应“单模型”质疑）

单模型结果最大的风险是“只在 DeepSeek 上成立”。第四轮在**完全相同的任务池、故障 seed、预算语义**下跑 3 个模型（`scripts/run_multimodel_live.py`）：每个模型先做 31 次无故障 calibration 定位能力档，再跑 186 个评测格（31 任务 × 2 臂 × clean+1 两 repeat + clean+4）。**V4 多模型 = V3 任务池 + HN 契约修正**：各模型的 budget 锚点复用 V3 calibration（逐任务 fault-free 轮数相同，`protocol.calibration.mode="reused"`、`reused_from="V3"`），因此 V3→V4 只改 HN schema；**复现命令只做 eval 与 from-records，不重新校准**（calibration 是只读输入，见下表与快速开始）。V3 ground-truth 加固（不可变 HN 任务 + 每模型块前重建 GT）保持不变。

| 档位（按价格） | 模型 | provider | 官方价格 $/M（入/出） | 无故障 placement |
|---|---|---|---|---|
| cheap | qwen3.8-flash | 阿里百炼 | 0.15 / 0.47 | 27/31（87.1%），4.00 轮 |
| mid | DeepSeek-V4.1-Flash-1017 | DeepSeek | 0.15 / 0.60 | 31/31（100%），3.32 轮 |
| strong | qwen4-max | 阿里百炼 | 1.413 / 4.24 | 29/31（93.5%），3.29 轮 |

**V4 结果（当前多模型主口径，HN 契约一致）**

| 模型 | clean+1 baseline | clean+1 guard | McNemar | tokens (b→g) | clean+4 baseline | clean+4 guard |
|---|---|---|---|---|---|---|
| qwen3.8-flash | **39/62 (62.9%, CI 50.5–73.8%)** | **62/62 (100%, CI 94.2–100%)** | **p=2.4e-07** | 453,407→308,053（-32.1%） | 29/31 (93.5%) | 31/31 (100%) |
| DeepSeek-V4.1-Flash | **40/62 (64.5%, CI 52.1–75.3%)** | **62/62 (100%)** | **p=4.8e-07** | 419,877→282,917（-32.6%） | 31/31 (100%) | 31/31 (100%) |
| qwen4-max | **43/62 (69.4%, CI 57.0–79.4%)** | **62/62 (100%)** | **p=3.8e-06** | 392,116→268,791（-31.5%） | 31/31 (100%) | 31/31 (100%) |

- `guard >= baseline` 在**所有模型 × 所有条件**成立（artifact `consistency` 字段）；紧预算 guard 三个模型全部 **100%**（ceiling effect），clean+1 的 baseline 失败全部被同轮救回；
- **“能力越弱，中间件收益越大”在 V4 下方向成立**：qwen3.8-flash 紧预算提升 **+37.1pp**（62.9%→100%），mid/strong 为 **+35.5pp / +30.6pp**；去掉 HN 任务后为 **+42.6 / +40.7 / +35.2pp**（cheap→strong），最弱模型收益最大。V3 的“不成立（mid 最大）”结论部分来自 HN 合成契约 bug 对不同模型的非对称影响，已被 V4 消除；
- **HN schema drift 已在 V4 修正**：V3 多模型两臂共享故意不一致的 `get_hn_item` schema（V3 HN 子集 baseline clean+1 仅 1/8、1/8、1/8），V4 改为一致 integer schema 后 baseline HN 子集 **8/8（三项模型）、clean+4 4/4**；因此 V3 中“HN 占 baseline 失败 20.6%–25.0%”的污染在多模型主口径中已消除。V3 保留为历史 drift artifact；
- **贵模型没有买到“无故障鲁棒性”**：qwen4-max 单价比 qwen3.8-flash 高约 9 倍，但 fault-free placement（29/31、3.29 轮）没有超过 DeepSeek-Flash（31/31、3.32 轮）；V4 中它也不再因 HN 契约问题获得额外“guard 修复空间”；
- **V4 guard 残余失败为 0**：guard 在 clean+1（62/62）和 clean+4（31/31）对三个模型都全通过，V3 中 qwen3.8-flash 的 5 个 clean+1 guard 失败未复现（本轮独立重跑 + HN 修正 + ground truth 新鲜度；记录可在 artifact records 中逐条核对）；
- 运行量：V4 三模型 558 格，wall **4,172s（~70min）**，成本 **$2.00**（复用 V3 per-model calibration，无额外校准花费）；注入瞬态 epoch baseline 627 / guard 642，guard 轮内恢复 **321 次**，agent 可见工具错误 clean+1 **133/136/134 → 0**、clean+4 78/73/74 → 0；
- **V3 历史对照（HN drift，非主口径）**：clean+1 baseline 28/62 (45.2%) / 32/62 (51.6%) / 34/62 (54.8%)，guard 57/62 (91.9%) / 62/62 / 62/62；clean+4 baseline 25/31 / 30/31 / 28/31，guard 全 31/31；成本 $2.08 + calibration $0.30 ≈ $2.38。artifact：[`benchmarks/toolguard/live_demo_multimodel_v3.json`](benchmarks/toolguard/live_demo_multimodel_v3.json)。

artifact：[`benchmarks/toolguard/live_demo_multimodel_v4.json`](benchmarks/toolguard/live_demo_multimodel_v4.json)（558 格逐条记录、三模型 placement/Wilson CI/成本、逐条修复事件、`tasks_per_model` 与每条记录的 `expected` 快照、`protocol.hn_schema=consistent`、`protocol.calibration.mode="reused"`/`reused_from="V3"` 指向复用锚点、`protocol.calibration.fresh_calibration` 给出“fresh calibration, not the exact artifact reproduction”的单独命令）。V2 版 artifact（`live_demo_multimodel.json`，含 karma 任务）保留为演进记录。

**这一轮的局限**：3 个模型是复制而非模型间假设检验；cheap/strong 同属 Qwen 家族；每个模型只做 1 次 calibration（V4 复用 V3 锚点，属受控对照；reproduce 只做 eval/from-records，不重新校准）；故障仍是确定性注入；紧预算 guard 已 100%，存在 ceiling effect（进一步提升空间只能靠更难的题）。

### 真实线上故障 trace（2026-11-25 新增）

live A/B 的故障是**确定性注入**（为了可复现与配对）；本轮补一条互补证据：直接抓**真实 public API 错误**，让中间件修，修好的调用**真实重放**验证——没有任何合成故障、没有 LLM 调用、成本 $0。

**方法**（两个新脚本，均可复现）：
1. `scripts/collect_real_fault_traces.py`：对 live demo 的 6 类真实公开 API 构造 **16 个真实错误场景**（未知国家/未知 PyPI 包/未知 HN id/非法坐标/类型不匹配等），记录真实返回的 `error_kind`/`error_message`/args/timestamp → `benchmarks/toolguard/real_traces/real_fault_traces.json`。捕获成功 **16/16**：invalid_argument 6、not_found 9、request_error 1。
2. `scripts/run_real_fault_repair.py`：把每条真实错误**只返回一次**给 `ToolGuard`（其它调用照常打真实 API）；guard 修复后调用真实 API，因此 “recovered” = **在线验证成功**，不是模拟成功 → `benchmarks/toolguard/real_traces/real_fault_repair_run.json`。

**结果（可逐条核对）**：

| 类别 | 数量 | 结果 |
|---|---|---|
| invalid_argument（契约/类型错误，修复值可从参数推导） | 4 | **4/4 修复并在线验证成功**：`story_id "8863"→8863`（error_hint_coercion）、`story_id 8863.0→8863`（integral-float coercion，2026-11-25 修）、`latitude/longitude "48.85"/"2.35"→float`（schema_coercion）、`year "2020"→2020`（error_hint_coercion） |
| invalid_argument（不可推导：非数字字符串 / 空必填字符串） | 2 | 0 修复——guard **不伪造**修复值 |
| not_found（未知国家/包/HN id/用户/汇率） | 9 | 0 修复——语义错误不可由中间件确定性修复，**拒绝伪造** |
| request_error（坐标越界 → 真实 HTTP 400） | 1 | 0 修复——非瞬态（`>=400` 非 retryable），不重试 |

- 结论：在真实线上错误上，中间件**只修可推导的契约/类型错误**（**4/4**），对其余 **12** 条语义/越界错误诚实失败；这支持“guard 不是拿失败换成功”的 claim；
- **integral-float 缺口已修**：本轮把 `8863.0→8863` 的 lossless integer coercion 同时补进 live guard 的 error-hint/schema coercion 与 engine，并由真实 trace 回放验证（修完 4/4）；离线 metrics 重算**逐字节未变**（该分支在离线提案中没有命中，不影响历史数字）；
- **在线验证的可用性区分**：若修复后的真实调用遇到 live API 的瞬态故障（timeout/rate_limit/server_error），runner 会自动重试并在证据中记为 `verification_status=api_unavailable`（与“修复失败”分开），避免把 API 抖动误记成中间件失败；
- **定位**：这是 repair layer 的隔离验证（无 LLM/agent 采样），**补充而非替代**注入故障 A/B；多步任务下的 baseline-vs-guard 因果仍以 V4 A/B 为准；
- **已接进 A/B 的故障源（新能力）**：live runner 新增 `--fault-source real-trace`（`live.RealTraceFaultBackend`）：对确定性选中的逻辑调用先回放一条**真实捕获错误**，然后再打真实 API；两臂共享同一故障面，注入的 trace id/kind 逐格记录。已跑 **12 格 smoke**（6 任务 × 2 臂，clean+1，$0.018，注入 7 条真实 trace：invalid_argument 6 + request_error 1）：baseline 5/6 vs guard 5/6——真实错误里多数属语义/不可回放修复类，guard 不能魔法提升；这证明该故障源是**鲁棒性检查**而非 headline 替代品，完整统计 A/B 留作可选后续；
- 证据由 `tests/test_toolguard/test_real_fault_traces.py` 固定（16 条 trace / 4 条预期恢复 / 12 条不可修复集合）与 `tests/test_toolguard/test_real_trace_backend.py`（确定性/工具匹配/kind 过滤/委托），防止证据腐化；`benchmarks/toolguard/real_traces/` 下的 JSON 属于**证据数据**而非 13 个契约 artifact 之一。

### V5 更难任务 pilot（2026-11-25 新增）

V4 的一个已知局限是 **ceiling effect**：三个模型在紧预算 clean+1 下 guard 全部 100%，看不出提升空间。本轮加了一个**默认不启用**的更难任务扩展（`--include-hard-tasks`，V4 主任务池不变）来做 pilot：

- **4 个 hard tasks**（更长链 + 多源派生算术 + 关系型答案）：`hard_gdp_triple_gap`（3 国 GDP→排序→gap）、`hard_weather_spread_three`（3 国天气→最暖城市+温差）、`hard_pypi_release_span`（3 包 latest release→最早包+跨包天数差）、`hard_hn_author_age_gap`（2 个 item→作者→账号年龄差）；pool 31→35（仅该 flag 下）；
- **方法**：先对这 4 个任务做 fault-free calibration（turns 3/4/3/3），再跑 `clean+1 × 3 repeats × 2 arms = 24 格`（fault 注入同 V4；成本 **$0.039 / 234s**）；
- **结果**：baseline **10/12（83.3%）** vs guard **12/12（100%）**——guard 仍然 ceiling；失败仅出现在 baseline 的 `hard_gdp_triple_gap`（1 格）与 `hard_pypi_release_span`（1 格），guard 每格录得 1–5 次轮内修复、turns 3 vs baseline 5–11；
- **负结果与设计含义**：单纯“加长链/加算术”**不能**打破 guard ceiling，因为该 pilot 的难度仍是**故障驱动**的，而 guard 把故障在轮内吸收（不消耗 agent 轮次）；要真正让 guard 也失败，需要 ① 无故障时也会失败的**推理难度**（两边都会失败），或 ② 超过 guard 重试预算的持续故障/不可修复错误（guard 也无能为力），或 ③ 更高的任务语义复杂度。本轮只记录该负结果与设计结论，未继续扩大 paid run；
- 证据：`benchmarks/toolguard/real_traces/hard_pilot_v5.json`（24 格记录、calibration、逐条修复事件）；默认 V4 主口径与 13 个契约 artifact **不受影响**。

## 架构：一个中间件，三种传输层

中间件只依赖 `ToolBackend` 协议（`schemas()` 返回工具清单，`call(name, arguments)` 返回统一 `CallResult`）：

| 后端 | 用途 | 额外能力 |
|---|---|---|
| `RecordedBackend` | 离线真实轨迹 + 发布方响应缓存复放 | — |
| `LiveBackend` / `LiveHardBackend` | 真实公开 HTTP API（6 / 12 工具） | — |
| `MCPBackend` + `MCPBridge` | 单个真实 MCP stdio server（12 工具） | transport 断链检测 + 自动重连 |
| `MCPMultiBackend` + `MCPBridge` | 多个 MCP server 合并工具表 | 多 server 路由、隐藏工具、catalog drift 别名 |

因此“接入新工具层”是 adapter 级别的工作，不是重写中间件；MCP demo 里 `ToolGuard` 本体零改动。MCP V2 覆盖的三类真实故障（server 进程硬崩溃/断链重连、server 侧 isError epoch、未知工具名漂移）最终都归一到中间件的同一套 `CallResult` 错误 taxonomy 上。

## 在线修复服务（repair-as-a-service，2026-12-06 新增）

上面三线证据都基于"中间件在进程内"或离线/live 脚本。本增量把同一套确定性修复做成**可部署的在线服务**：调用方在工具调用失败后把 `(tool_name, arguments, error, query?)` 发给服务，拿回修复提议后自己重试。服务**不执行工具、不做代理**，只复用 `repair_failure` 的规则；修复算法与离线/live 口径不变。

### 架构

```text
HTTP (FastAPI)   /healthz  /v1/repair  /metrics  /v1/admin/reload
MCP  (FastMCP)   repair_tool_call（stdio / streamable-http）
                        │
                ToolGuardService（深模块：fail-open + 超时 + metrics + 热更新）
                        │
                RuleSet（toolguard-ruleset/1：schemas + memory + extractors + 内容版本）
```

- 规则集离线构建：`python scripts/build_toolguard_ruleset.py`（默认全部成功调用；`--models fixed-three` 为评测口径），产物约 2.1 MB，`data/` gitignored。
- 启动加载规则集；`POST /v1/admin/reload` 原子热更新（失败保留旧版本）。
- fail-open：内部异常/超时（默认 2000ms）/规则集不可用统一返回 `decision=error|not_ready`、`repaired=false`，HTTP 仍 200，调用方不会被服务阻塞。
- 可观测：`/metrics` 输出 Prometheus 文本（请求计数、延迟直方图、reload 计数、429 限流计数、版本 gauge）；每条请求一行 JSON 日志。
- 可选鉴权：设置 `TOOLGUARD_SERVICE_KEY` 后 `/v1/*` 与 `/metrics` 需要 `X-API-Key`；`/healthz` 豁免；MCP streamable-http 同样需要该 key，stdio 不鉴权。

### 本机受控验证（2026-12-06，Windows 10 / Python 3.13 / uvicorn 0.52.1）

- 53 个服务测试（RuleSet 7 / Service 23 / HTTP 17 / MCP 6）；全仓 515 tests 全绿。（2026-12-08 生产化补丁后为 **81 个服务测试 / 全仓 544 passed**。）
- 真实规则集 2,140,105 B、version `dbd72d0c5b22`；`trends_for_youtube_music_api_detailed` 的 `country` 修复与 CLI 一致（`{"country":"US"}`，`memory_value_normalize:country`）。
- 压测（单机、单 payload、1000 请求/档、conc16 重复 3 次）：

| uvicorn workers | conc16 median rps | p50 | p99 |
|---|---|---|---|
| 1 | 707 | 19.2 ms | 43.4 ms |
| 2 | 1126 | 12.8 ms | 26.4 ms |
| 4 | 1151 | 13.1 ms | 28.0 ms |

  2 worker 相对 1 worker 约 **+59%**；4 worker 与 2 worker 基本持平。以上是本机受控测量，不是生产延迟；Windows 上 `uvicorn --workers` 被 terminate 时会遗留 worker 进程，压测脚本用 `taskkill /T` 清理。
- Docker：`python scripts/build_toolguard_ruleset.py && docker build -f Dockerfile.service -t toolguard-service .`；镜像 `inspect.Size` 151 MB、非 root、`HEALTHCHECK /healthz`。
- **query 文本抽取的对照（负结果）**：对 969 条可评估失败，比较服务路径（带 `extractor_map` + 任务文本）与 CLI 路径（无 extractor）：两者都修复 **594** 条，服务独有修复 **0 条**。extractor 在其中 30 条被接受，但这 30 条在 CLI 路径下全部由 `memory_replay_successful_call` 修复——在完整成功记忆下，文本抽取与记忆重放重叠，边际增量为 0。fixed-three 口径同样为 579/579、独有 0。
- 限制：超时后线程不可取消（结果丢弃）；MCP HTTP 面需 `X-API-Key`（stdio 不鉴权，生产仍需网络层隔离/TLS）；热更新需显式调用；单 payload/单机压测；规则集不进 git（构建产物）。

### 生产化增量（2026-12-08，PR #5）

- 可选 HTTP 限流：`TOOLGUARD_RATE_LIMIT_PER_MINUTE`（默认 0 关闭）；`/v1/*` 超限返回 429；`/healthz`、`/metrics` 豁免；进程内滑动窗口，4096 key 硬上限 + LRU 淘汰（内存上限，不防 key 轮换绕过）。
- Prometheus：`deploy/observability/{docker-compose,prometheus,alerts}.yml`；5s scrape；3 条告警（repair error ratio、p99、reload failure）；`/metrics` 新增 `toolguard_service_rate_limited_total`。
- CI 证据门禁：`.github/workflows/ci.yml` 的 evidence job 只读跑 artifact 契约与 rescore（756 条 0 变化）。
- 审计日志：`TOOLGUARD_LOG_FILE` 追加 JSON lines；镜像 `/app/logs` + compose 卷；无轮转。
- MCP HTTP：设置 `TOOLGUARD_SERVICE_KEY` 时 streamable-http 需要 `X-API-Key`（无/错/非 ASCII 均 401）；stdio 不鉴权；无 TLS。
- 测试：81 个服务测试；全仓 544 passed（2026-12-08）。

### 复现

```bash
python scripts/build_toolguard_ruleset.py
python -m pytest tests/test_toolguard_service -q -p no:cacheprovider
python -m uvicorn tool_evolution.toolguard.service.api:app --host 127.0.0.1 --port 8000
python -m tool_evolution.toolguard.service.mcp_server --transport stdio
python scripts/bench_toolguard_service.py --mode http --http-workers 1,2 --concurrency 1,4,16 --requests 1000
python scripts/experiment_service_query_contrast.py
```

## 工作原理（五级修复，便宜且通用的优先）

1. **确定性 schema 规则**：函数名纠错、删除/重命名 schema 外参数、schema 默认值补必填、类型转换；
2. **学习式任务文本抽取**（跨任务泛化核心）：在训练集上按参数名学习“哪个抽取器能从任务文本中取到该参数的真实值”（ISO 日期 / 年月 / 年份 / 引号关键词 / 数字 / 国家码），部署时对未见任务直接抽取缺失参数；
3. **经验记忆**：同一 task/function 曾在有效轨迹中成功 → 重放那次成功调用；
4. **学习式参数众数**：同函数成功调用的参数取值分布；
5. **schema 默认值补全**：错误未给参数名时，用 schema 声明的 example/default 补全（**未验证提议**）。

修复提议先登记、再做**完整结构校验**（`src/tool_evolution/toolguard/schema_check.py`）：函数存在、参数在 schema 内、必填齐全，且按 schema 实际声明的约束检查**类型 / enum / format / 数值范围 / 字符串长度与 pattern / 数组 items**（schema 没声明的约束不强行编造；format 的 date/time/date-time 用真实日历校验，`2024-02-30`、`99:99:99` 会失败，未知 format 仍是注解不报错）；未通过的提议计入“被 schema 拒绝”而非静默丢弃，live guard 在把修复后的调用发给 backend 之前做同一套校验并记录 `schema_errors`（拒绝的修复返回原错误，不静默放过）。另外做两类外部验证：
- **value agreement**：修复后的参数值是否与同一任务/函数某次真实成功调用完全一致；
- **cache verification**：修复后的调用是否在真实响应缓存中命中且返回成功。

## 数据来源

- 轨迹：StableToolBench baseline trajectory release（Apache-2.0，公开）；**7,636 条 trace、30,277 条原始记录调用（剔除 157 条 DFS sentinel 后 30,120 条评估）**
- 工具 schema：同一 release 的 solvable_queries `api_list`（2,461 个函数）
- 真实响应缓存：ToolBench Apr-2024 缓存（仅用于修复结果的补充验证；覆盖参考解输入，最终尝试命中率 51.6%）
- 数据不随仓库提交；`scripts/download_toolguard_data.py` 从 HuggingFace 镜像下载

## 产物与复现溯源

每个 artifact 都能追溯到产生它的代码/任务池版本。**任务池随版本演进**（V1 20 任务 → V2 32 任务 → V3 31 任务、漂移加固 GT → V4 同任务池仅修 HN 契约），因此历史 artifact 的数字与当前脚本默认输出不保证逐位一致；历史数字用对应 commit 的代码复现，**当前主口径：单模型 V4、多模型 V4、MCP v3**（V3 单/多模型保留为 HN drift 能力演示）。

| Artifact | 实验 | 产生 commit | 复现 |
|---|---|---|---|
| `metrics.json` | 离线真实轨迹评测 v3（LOMO / cross_model / cross_group，严格 schema 漏斗） | 本轮证据链修复（生成脚本新增） | 下载/解析轨迹后依次运行 `eval_toolguard_rules.py`（默认 + `--lomo-train-policy exclude-fold`）与 `python scripts/build_metrics_artifact.py`（见快速开始） |
| `live_demo.json` | live v1：6 API / 27 短任务 / 两条件 | `b0564ae` | `python scripts/run_live_demo.py` |
| `live_demo_hard.json` | 困难任务 V1：20 任务 / 单预算 | `02ac71a` | checkout `02ac71a` 后运行 V1 脚本 |
| `live_demo_hard_v2.json` | 单模型预算扫描 V2：32 任务 / 3 档预算 / 重复 | `43c4e89` | checkout `43c4e89` 后运行 `run_live_demo_hard_v2.py` |
| `live_demo_hard_v3.json` | 单模型预算扫描 V3：31 任务 / 漂移加固 GT / **HN schema drift（契约修复能力演示，非当前主口径）**；本轮用 `--from-records` 重建，重算 failure_mode、修 reproduce（含 `--hn-schema drifting` 与真实输出路径），**数字未变** | `8c76d4c` 产物，本轮未重跑 | `--hn-schema drifting` + `--from-records` 重建（见快速开始） |
| `live_demo_hard_v4.json` | 单模型预算扫描 **V4（当前主口径）**：V3 31 任务池 + HN 契约修正（consistent schema）；310 格，clean+1 baseline 59/93 vs guard 93/93 | 本轮（重跑） | `--hn-schema consistent --workers 2 --calibration .scratch/toolguard/hard_calibration_v3.json --output benchmarks/toolguard/live_demo_hard_v4.json`（复用 V3 预算锚点） |
| `mcp_demo.json` | MCP V1：单 server / 10 任务 | `b1d7609` | checkout `b1d7609` |
| `mcp_demo_v2.json` | MCP V2：双 server / 崩溃重连 / catalog drift / 16 任务（历史协议） | `a1f8b23` | checkout `a1f8b23` |
| `mcp_demo_v3.json` | MCP V3：baseline/guard **分开校准**、以 baseline fault-free 轮数做预算锚点 | 本轮（重跑） | `--mode calibrate`（两臂分开测）+ `--budget-anchor baseline --workers 2` |
| `live_demo_multimodel.json` | 多模型 V2：3 模型 / 576 格（含直播 karma 任务） | `fb13a1f` | checkout `fb13a1f` |
| `live_demo_multimodel_v3.json` | 多模型 V3（历史，HN drift 能力演示）：3 模型 / 558 格 / 漂移加固 GT；本轮用 `--from-records` 重建，重算 failure_mode、补 `tasks_per_model`、修 reproduce（含 `--hn-schema drifting` 与真实输出路径），**数字未变**；calibration provenance=`fresh`（该 anchor 为 V3 本次运行测量，后由 V4 复用），reproduce 不重新校准 | `dcd5f20` 产物，本轮未重跑 | `--mode eval --hn-schema drifting --calibration .scratch/toolguard/multimodel_calibration.json --output benchmarks/toolguard/live_demo_multimodel_v3.json` + `--from-records`；旧运行见 commit `dcd5f20` |
| `live_demo_multimodel_v4.json` | 多模型 **V4（当前主口径）**：V3 任务池 + HN 契约修正（consistent）；558 格，clean+1 baseline 39/62 / 40/62 / 43/62 vs guard 62/62 | 本轮（重跑） | `--mode eval --hn-schema consistent --workers 2 --calibration .scratch/toolguard/multimodel_calibration.json --calibration-mode reused --calibration-reused-from V3 --output benchmarks/toolguard/live_demo_multimodel_v4.json`（复用 V3 per-model 锚点；**不重新校准**，fresh 校准用 `protocol.calibration.fresh_calibration` 的单独命令写到 `*_v4_fresh.json`） |
| `live_demo_hard_v3_hnconsistent.json` | HN schema drift **归因对照**（促成 V4 修复）：31 任务 / clean+1 / 3 repeats / 186 格；baseline 51/93→61/93，HN 子集 2/12→12/12 | 本轮（重跑） | `--budgets clean+1 --repeats clean+1:3 --hn-schema consistent --workers 2 --calibration .scratch/toolguard/hard_calibration_v3.json` |
| `real_traces/*.json`（证据数据，非 contract artifact） | 真实线上错误 trace（16 条）+ repair-layer 在线验证（4/4 可推导契约错误恢复，12 条语义错误诚实失败）+ real-trace A/B smoke（12 格，6-task 子集，非 V4 主口径）+ V5 hard-task pilot（24 格，ceiling 负结果）。reproduce 为 artifact-specific（`--fault-source real-trace` 的 6-task 子集 / `--include-hard-tasks` + 4 个 hard task id / 实际输出路径），可用 `--update-metadata` 离线重建元数据（records/aggregate 不变） | 本轮 | `collect_real_fault_traces.py`、`run_real_fault_repair.py`、`run_live_demo_hard_v2.py --fault-source real-trace`、`run_live_demo_hard_v2.py --include-hard-tasks`（见快速开始） |

一致性由 `python scripts/validate_toolguard_artifacts.py`（以及 `tests/test_toolguard/test_artifact_contracts.py`）检查：artifact 的 aggregate 中 **success/rate/Wilson/turns/tokens/tool_errors/p 等所有派生字段**都必须能从逐条 records 重算（`src/tool_evolution/toolguard/artifact_metrics.py`），`metrics.json` 的比率与 schema 漏斗由同一模块复算；必须有 limitations/reproduce、复现脚本必须存在、**reproduce 中写 `--output` 的命令若指向 `benchmarks/toolguard/` 必须指向该 artifact 自身**、每套 calibration 的 task-id 集合（顶层 `calibration.tasks`、多模型 `calibration.models[*].tasks`、单模型 `protocol.calibration.tasks`）必须与 artifact 任务池一致、多模型 `tasks_per_model` 快照必须与每条记录的 `expected` 一致。多模型 artifact 的 calibration 是**只读输入**：`protocol.calibration.mode`（`fresh`/`reused`）/`reused_from`/`required_input`/`reproduce_regenerates_calibration=false`/`fresh_calibration` 显式记录 provenance，reproduce 不包含 `--mode calibrate`；`--from-records` / `--update-metadata` 从 checkpoint 保留这些字段（不按文件名推断）。历史/证据 artifact 的元数据可用 `--from-records` / `--update-metadata` **离线**重建（不调用 API，数据块逐字节不变，见 `tests/test_toolguard/test_evidence_artifact_repro.py`）。篡改上述任一字段都会被 `tests/test_toolguard/test_artifact_tamper.py` 的负例抓住。比较类 artifact（含 V3 多模型，产生于关系验证器之前）用新验证器离线重判 **756 条记录，success 变化 0**（`python scripts/rescore_toolguard_verifier.py`，只读、不改 artifact）。

## 快速开始

```bash
python scripts/download_toolguard_data.py --data-dir .scratch/toolguard
python scripts/parse_toolbench_trajectories.py --input .scratch/toolguard/baselines/data_baselines --output-dir .scratch/toolguard
# 离线评测 + 确定性重建 metrics.json（严格 schema 漏斗；无需 API key）
python scripts/eval_toolguard_rules.py --output .scratch/toolguard/rules_eval.json
python scripts/eval_toolguard_rules.py --lomo-train-policy exclude-fold \
  --output .scratch/toolguard/rules_eval_lomo_true.json
python scripts/build_metrics_artifact.py --parser-stats .scratch/toolguard/stats.json
python scripts/toolguard_cli.py summary

# 修复一个失败调用
python scripts/toolguard_cli.py repair \
  --tool-name trends_for_youtube_music_api_detailed \
  --arguments '{"country": "ZZ"}' \
  --error "The country code 'ZZ' is not recognized or not supported."

# live 端到端 demo（需要 .env 中的 TOOLEVO_DEEPSEEK_API_KEY；真实公开 API，无其他 key）
python scripts/run_live_demo.py
python scripts/run_live_demo.py --max-turns 4 --p-timeout 0.35 --p-rate-limit 0.15

# 单模型预算扫描（V4 当前主口径：31 任务 + HN 契约修正；约 25 分钟，2 worker）
# 预算锚点复用 V3 的 calibration（同一逐任务 fault-free 轮数，schema 是唯一变量）。
# 若要做一次全新校准，也可先跑：python scripts/run_live_demo_hard_v2.py --mode calibrate --hn-schema consistent --calibration .scratch/toolguard/hard_calibration_v4_fresh.json
# 注意：.scratch/toolguard/hard_calibration_v4.json 是 real-trace smoke 的 probe 校准输入（calibration.source），
# 不要覆盖它；optional fresh V4 校准写 *_fresh.json（如 hard_calibration_v4_fresh.json）。
python scripts/run_live_demo_hard_v2.py --hn-schema consistent --workers 2 \
  --calibration .scratch/toolguard/hard_calibration_v3.json \
  --output benchmarks/toolguard/live_demo_hard_v4.json
# V4 artifact 从 checkpoint 记录重建（免费、不调用 API）：重算 aggregate/failure_mode、修 reproduce 路径
python scripts/run_live_demo_hard_v2.py --from-records --output benchmarks/toolguard/live_demo_hard_v4.json

# MCP 集成：双 stdio server + server 崩溃重连 + catalog drift（需要真实进程管道，不能在工作区沙箱内运行）
python scripts/run_mcp_demo_v2.py --mode calibrate
python scripts/run_mcp_demo_v2.py --workers 2 --output benchmarks/toolguard/mcp_demo_v2.json
# MCP baseline/guard 分开校准（2026-11-24 P1-2 修正）：两臂各测一次无故障轮数，预算锚定 baseline
python scripts/run_mcp_demo_v2.py --mode calibrate --calibration .scratch/toolguard/mcp_calibration_v3.json
python scripts/run_mcp_demo_v2.py --budget-anchor baseline --workers 2 \
  --calibration .scratch/toolguard/mcp_calibration_v3.json \
  --output benchmarks/toolguard/mcp_demo_v3.json

# HN schema drift 归因对照（2026-11-24 P1-1，促成 V4 修复）：只把 get_hn_item.story_id 改成 integer
python scripts/run_live_demo_hard_v2.py --budgets clean+1 --repeats clean+1:3 --hn-schema consistent \
  --workers 2 --calibration .scratch/toolguard/hard_calibration_v3.json \
  --output benchmarks/toolguard/live_demo_hard_v3_hnconsistent.json
# V3 HN-drift 能力演示 artifact 的复现/重建（历史，非主口径；用旧 calibration 与 drifting schema）
python scripts/run_live_demo_hard_v2.py --hn-schema drifting --workers 2 \
  --calibration .scratch/toolguard/hard_calibration_v3.json \
  --output benchmarks/toolguard/live_demo_hard_v3.json
python scripts/run_live_demo_hard_v2.py --from-records --output benchmarks/toolguard/live_demo_hard_v3.json
# 只刷新元数据（experiment/protocol/limitations/reproduce），records/aggregate 逐字节不变（离线）
python scripts/run_live_demo_hard_v2.py --update-metadata --output benchmarks/toolguard/live_demo_hard_v3_hnconsistent.json
python scripts/run_live_demo_hard_v2.py --update-metadata --output benchmarks/toolguard/real_traces/hard_pilot_v5.json

# 多模型复制：需要 TOOLEVO_QWEN_API_KEY（qwen3.8-flash + qwen4-max）与 TOOLEVO_DEEPSEEK_API_KEY
python scripts/check_providers.py --smoke        # 先验证 key / 工具调用 / model id（不打印 key）
# 复现 V4 主口径 artifact（当前主口径）：eval + 从 checkpoint 重建；calibration 是只读输入，不重新校准
python scripts/run_multimodel_live.py --mode eval --hn-schema consistent --workers 2 \
  --calibration .scratch/toolguard/multimodel_calibration.json \
  --calibration-mode reused --calibration-reused-from V3 \
  --output benchmarks/toolguard/live_demo_multimodel_v4.json
python scripts/run_multimodel_live.py --from-records --output benchmarks/toolguard/live_demo_multimodel_v4.json  # 从 checkpoint 重建 artifact（离线）
# V3 历史 artifact（HN drift 能力演示）：eval + from-records；同样不覆盖共享 calibration
python scripts/run_multimodel_live.py --mode eval --hn-schema drifting --workers 2 \
  --calibration .scratch/toolguard/multimodel_calibration.json \
  --output benchmarks/toolguard/live_demo_multimodel_v3.json
python scripts/run_multimodel_live.py --from-records --output benchmarks/toolguard/live_demo_multimodel_v3.json
# 若确实要一次全新校准（fresh calibration, not the exact artifact reproduction）：
# 显式写到 *_fresh.json，绝不覆盖 V3/V4 共享的只读 anchor
python scripts/run_multimodel_live.py --mode calibrate --hn-schema consistent \
  --calibration .scratch/toolguard/multimodel_calibration_v4_fresh.json
python scripts/run_multimodel_live.py --mode calibrate --hn-schema drifting \
  --calibration .scratch/toolguard/multimodel_calibration_v3_fresh.json

# artifact 一致性（aggregate ↔ records、reproduce/limitations 完整）
python scripts/validate_toolguard_artifacts.py
# 从 artifact 重算所有主数字（供审阅/复核，无需 API key）
python scripts/toolguard_evidence_summary.py
# 用关系验证器离线重判已提交 artifact 的比较类答案（只读，不改 artifact）
python scripts/rescore_toolguard_verifier.py

# 真实线上故障 trace（只打免费公开 API，无 LLM/无付费）：采集 + repair-layer 在线验证
python scripts/collect_real_fault_traces.py
python scripts/run_real_fault_repair.py

# real-trace 作为 A/B 故障源（鲁棒性检查；非 headline 协议）
# 6-task 子集 + artifact-specific 复现（完整命令含 probe 校准，见 real_trace_ab_smoke.json 的 reproduce 字段）
python scripts/run_live_demo_hard_v2.py --fault-source real-trace \
  --task-ids capital_weather_japan,population_sum_australia_canada,pypi_release_date_httpx,hn_item_8863_author_account_year,fx_usd_cny_100,gdp_ratio_bern_canberra \
  --budgets clean+1 --repeats clean+1:1 --hn-schema consistent --workers 1 \
  --calibration .scratch/toolguard/hard_calibration_v4.json \
  --output benchmarks/toolguard/real_traces/real_trace_ab_smoke.json

# V5 更难任务 pilot（opt-in；默认 V4 pool 不变）
python scripts/run_live_demo_hard_v2.py --mode calibrate --include-hard-tasks \
  --task-ids hard_gdp_triple_gap,hard_weather_spread_three,hard_pypi_release_span,hard_hn_author_age_gap \
  --calibration .scratch/toolguard/hard_calibration_v5.json
python scripts/run_live_demo_hard_v2.py --include-hard-tasks \
  --task-ids hard_gdp_triple_gap,hard_weather_spread_three,hard_pypi_release_span,hard_hn_author_age_gap \
  --budgets clean+1 --repeats clean+1:3 --calibration .scratch/toolguard/hard_calibration_v5.json \
  --workers 2 --output benchmarks/toolguard/real_traces/hard_pilot_v5.json

python -m pytest tests/test_toolguard -q -p no:cacheprovider
```

> task-pool 版本：V1 20 任务、V2 32 任务、V3/V4 31 任务（V4 = V3 + HN 契约修正）。历史 artifact 用对应 commit 的代码复现（见上表），**当前主口径：单模型 `live_demo_hard_v4.json`，多模型 `live_demo_multimodel_v4.json`，MCP `mcp_demo_v3.json`**；HN 归因对照为 `live_demo_hard_v3_hnconsistent.json`，V3 单/多模型保留为契约修复能力演示。
> 多模型轴的 key 放在仓库根 `.env`（见 [.env.example](.env.example)），`.env` 已 gitignore，永不提交。

artifact：[`benchmarks/toolguard/metrics.json`](benchmarks/toolguard/metrics.json)（含完整口径、分规则验证与局限）

## 局限与下一步

- **离线覆盖率采用两层证据，且 schema 索引已按记录证据修正（2026-11-25）**：`schema_valid_rate` 现在是 89.0%（LOMO，含 131 条 coercion）/ 82.1%（cross-model）/ 100%（cross-group，唯一被证伪的日期参数类型已修正）；accepted 覆盖 = schema-valid + value-verified。上游 `api_list` 的 4 处类型错误与 7 个空参数列表已按记录证据修正（`dataset.schema_index`、`protocol.schema_fidelity` 逐条留痕，类型修正与参数回填同一门槛：≥3 个成功样本、≥90% 一致；不改 required、不做 integer↔number 拓宽）。**不能**再把 54.8% / 75% 说成“schema 合法修复覆盖率”，也不能把修复后的 89.0% 说成旧口径；
- **LOMO 名不副实（已如实标注）**：主协议是“固定三模型训练 universe、逐模型留出”，gpt-4-0613 / gpt-4-turbo-preview 从不进入训练；真 LOMO 敏感性为 **578/969=59.7%**（`results.lomo_sensitivity_exclude_fold`）；
- 离线 replay：缓存只覆盖参考解输入（最终尝试命中率 51.6%），修复验证命中 **48/557=8.6%**，未命中不等于失败；
- value agreement 只在“某模型解过同一任务”时可验证，是严格下界；
- 服务端/瞬态错误（全数据集 96 条）离线不可确定性修复；
- 数据解析把 **20 条**无法解析的 observation 按成功处理（0.07%），可能低估真实失败；30,120 是**记录调用/重试次数**，来自 7,636 条 trace（764 个唯一 query、2,303 个唯一 (query, tool)），不是 30,120 个独立任务；
- live 单模型结果来自 `deepseek-v4-flash`；多模型轮覆盖 **qwen3.8-flash / DeepSeek-V4.1-Flash / qwen4-max** 三个模型（cheap/strong 同属 Qwen 家族），是**复制**而非模型间假设检验；
- 故障/崩溃/漂移都是**确定性注入**，不是生产观测；`clean+N` 预算锚定在“每任务一次无故障 calibration”，calibration 本身是点估计；
- `clean+1` 是受控压力条件，不能解读为“真实生产故障率下 baseline 会失败 X%”；正确读法是**成功-预算曲线**：预算越低 baseline 越差、guard 恒定；预算充足时成功率持平、guard 成本更低；
- 任务池随版本演进（V1 20 / V2 32 / V3/V4 31 任务，V3→V4 只改 HN schema）：**不同 artifact 的绝对数字不要横向逐位比较**；同一 artifact 内的 baseline-vs-guard 配对才是有效证据，跨版本请以 **V4 主口径**为准（V3 与 V4 的受控差异见第二轮）；
- 直播可变 ground truth：V3 已把会漂移的 HN karma 换成不可变账号创建年份，并在每个模型块前重建 ground truth；但天气/FX 仍是当前值，跨模型块/跨 run 的瞬时偏差仍可能带来极小量假阴性；artifact 的 tasks 元数据如从 checkpoint 重建，数值可能与运行时刻略有差异（`--from-records` 现在会从记录的 `expected` 快照重建 `tasks_per_model`，不再丢快照）；
- **验证器（P0-3）**：比较类任务已改为关系断言（winner 必须被断言、与数值排序一致，处理否定词/million 等单位/多候选；V1 的版本比较也改成真正的版本号比较）。用新验证器离线重判已提交 artifact 的 **756 条**比较类记录（含单/多模型 V4），success **0 变化**（611→611），说明已提交数据未被发现污染；但旧验证器无法排除反向答案，旧成功率只能视为上界。V1 两个 artifact 没有保存逐条 answer，无法离线重判；
- **失败模式分类（P0 附带）**：旧 `classify_failure()` 会被 expected 里的 story_id/经纬度等 metadata 标量误触发，把“完全没回答”标成 `format_miss`。代码已修（只考虑答案字段）；V4 主口径在生成时即用修正后的分类器；两个 V3 artifact 已用 `--from-records` 从 checkpoint 重建并**重算了 failure_mode**（多模型 V3：format_miss 20→3、no_expected_value 2→19，其余标签不变），reproduce 输出路径同时修正；
- **HN schema drift 已在单/多模型 V4 主口径修复（P1-1）**：V3 故意注入的 `get_hn_item` schema/后端类型不一致，在 V4 中改为一致 integer schema；单/多模型都复用各自 V3 calibration 作预算锚点，因此 V3→V4 的受控差异 = HN 契约修复。单模型：HN 子集 baseline clean+1 **2/12 → 12/12**，baseline **51/93 → 59/93**、差距 **42 → 34 格**（非 HN 独立复跑 ±2 格波动）。多模型：HN 子集 baseline clean+1 **1/8 → 8/8**（三个模型）、clean+4 **0–3/4 → 4/4**，clean+1 baseline 28/62→39/62、32/62→40/62、34/62→43/62，guard 三个模型 62/62。V3 保留为“契约修复能力演示”（guard 用 backend error-hint coercion 修 HN）；归因对照 `live_demo_hard_v3_hnconsistent.json`（186 格，$0.18/658s）；
- **MCP baseline 预算不对称（P1-2，已重跑修正）**：旧 V2 用 guard 校准 budget；新 `mcp_demo_v3.json` 两臂分别校准、预算锚定 baseline fault-free 轮数。结果：clean+1 baseline **13/32（40.6%）** vs guard **32/32（100%）**（p=3.81e-06）、clean+4 14/16 vs 16/16；baseline 在 fx 任务上获得更多预算（这是更公平而非更弱的对照），guard 优势仍为 +59.4pp。旧 V2 artifact 保留为历史；
- qwen4-max 在本任务集上没有表现出比 DeepSeek-Flash 更强的 fault-free 能力（V3：29/31 vs 31/31），"贵模型=更可靠"不成立；
- MCP V2 中 server 崩溃（第 2 次调用 `os._exit`）与 catalog drift（`fetch_exchange_rate` 别名）也是注入场景，其余（stdio 传输、进程死亡与重连、多 server 路由、HTTP、LLM）都是真实的；
- MCP stdio 需要真实子进程管道（受限沙箱内需放宽权限），测试用 MCP SDK 内存 transport 覆盖 adapter 逻辑；
- 免费公开 API 非生产级：GitHub 限流已从任务集移除，API 漂移可能影响复跑；
- 下一步（待执行）：① schema 索引保真度已按证据修正（4 处类型 + 7 个参数；类型修正与参数回填都执行 ≥3 成功样本/≥90% 一致门槛）；剩余无足够证据的缺陷仍如实报告，继续收集样本即可扩展；② 真实线上故障 trace 已用于 repair-layer 验证（4/4 可推导契约错误修复并在线验证，12 条语义错误诚实失败），integral-float→integer 缺口已修；`--fault-source real-trace` 已接进 A/B 并完成 12 格 smoke；③ 三个模型的紧预算 guard 已全部到 100%（V5 hard pilot 仍是 100%），说明 ceiling 需要“无故障也会失败的推理难度 / 超过 guard 重试预算的故障 / 更高语义复杂度”来打破，单纯加长链无效（负结果已记录）；④ 把 HN 契约修正推广到更多任务族/工具（当前只有 HN 一个合成契约缺陷）。
