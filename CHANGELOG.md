# Changelog

本文件记录 `tidaltolabs-agent-evolve` 的重要变更，遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 与语义化版本规范（PEP 440 预发布映射）。

## [1.5.1] - 2026-12-30

### 变更
- 本仓无破坏变更，随 `agent-kit v1.5.1` 锁步发版并对齐全部 5 条 `tidaltolabs-agent-*` 依赖边界（`protocol`、`llm`、`core`、`eval` 及 optional `runtime`）至 `>=1.5.1,<2.0`。
- 同步更新 `src/tidaltolabs/agent_evolve/__init__.py` 与 `templates/Dockerfile.evolve` 默认版本至 `1.5.1`。

## [1.5.0] - 2026-12-30

### 新增与增强
- **G2（常驻提示词口径与 6 项顶层汇总指标）**：在 `_summary_helpers.py` 新增并导出 `compute_always_on_prompt_chars`（优先按 `surface_spec.always_on_keys` 去重累加，未配置时回落全量 `system_prompts`）；`build_unified_eval_summary` 新增可选参数 `surface_spec` 透传至 `compute_always_on_prompt_chars` 与 `worker.py` 口径保持一致；`build_unified_eval_summary` 与 `build_archive_payloads` 统一写入 `diag_score`、`regression_score`、`holdout_score`、`tool_error_rate`、`avg_steps`、`prompt_chars` 6 项顶层汇总指标（未评严格保留 `None`）；`_engine_helpers`、`engine` 与 `worker` 统一按常驻口径计算并透传 `prompt_chars` 至 `eval_report.json`、`eval_summary` 与 `EvolveStageEvent`（移除 `worker._count_prompt_chars`）。
- **G4（三级槽位参数继承与计时抖动修复）**：`StrongLlmSlotConfig.for_role` 实现 `override -> role_max -> self` 三级 `max_tokens` / `temperature` / `top_p` 继承（使用 `dataclasses.replace` 返回新实例，不突变原对象）；`tests/test_v132_enhancements.py` 的 `test_r11_round2_linear_brace_matching_no_quadratic` 接入 `_timing_budget_ms` 覆盖率倍率放宽，消除 CI 计时抖动。

### 修复（R14）
- **R14-PY-P1-05（空样本与零步数严格 `None != 0`）**：`ProbeResult.avg_steps`、`ThreeSetEvaluation.tool_error_rate` 与 `avg_steps` 类型放宽为 `float | None` 且默认 `None`；`evaluator.py` / `probe_runner.py` 在空样本或无有效步数（`step_total == 0` / `total_steps == 0`）时严格返回 `None` 而非 `0.0`，有有效步数且零错误时仍正常返回 `0.0`。

### 变更
- 锁步升版至 `1.5.0`，对齐全部 5 条 `tidaltolabs-*` 依赖边界（`protocol`、`llm`、`core`、`eval` 及 optional `runtime`）至 `>=1.5.0,<2.0`，同步更新 `src/tidaltolabs/agent_evolve/__init__.py` 与 `templates/Dockerfile.evolve` 默认版本至 `1.5.0`。

## [1.4.1] - 2026-12-30

### 新增与增强
- **F2（`None != 0` 全链路空安全）**：`OfflineThreeSetEvaluator.evaluate_set` 在空样本集或存在 `ungraded` 时严守 `pass_rate=None`（绝不伪造 `0.0`）；`_summary_helpers.py` 与 `engine.py` 对可空 `pass_rate` / delta 执行空安全排序、判空与过滤，保持 `ExperienceEntry.metric_deltas` 1.x 兼容。
- **F3（URL 安全归一化与槽位/角色级生成参数）**：新增导出 `normalize_openai_compat_url`，通过循环 `unquote` 防穿越校验与幂等 `/v1` 归一化杜绝反代路径重复拼接与绕过；`StrongLlmSlotConfig` / `ProbeLlmSlotConfig` 新增可选 `max_tokens`、`temperature`、`top_p` 及角色级 `*_max_tokens`（含 `env_config.py` / `app.py` 7 项环境变量透传）。
- **F4（状态解码防护与游标批写）**：新增导出 `EvolveStateDecodeError`（HTTP 502 / `STATE_PAYLOAD_DECODE_ERROR`），拒收 `text/html`、`application/problem+json` 及疑似 HTTP 错误信封载荷；`RestTraceSourceConfig` 新增 `cursor_commit_every_pages=1`，支持按页批写游标并在 `finally` 落盘最后成功页。

### 修复与加固（CI 稳定性 + R13 2 P1 + 4 P2 核销）
- **CI 递归与性能稳定性**：`_json_scan_helpers.py` 的 `_try_parse_whole_json_dict` 与 `_try_parse_fence_dict` 在深度 `<= 1000` 遇 `RecursionError` 时统一回落线性扫描器；放宽 `tests/test_v140_r12_fixes.py` 中 `dec_fence_plus_tail` 绝对耗时阈值并补强线性比率断言。
- **R13 红队审计全量核销**：
  - **[P1-1]** `normalize_openai_compat_url` 循环 `unquote`（上限 8 轮）拦截编码/解码穿越片段（`%2e/%2f/%5c/%25`、`..`、`//`、`\`、控制符），补齐 `base_path.endswith(ep)` 与 `ep=='/v1'` 幂等归一化。
  - **[P1-2]** `OfflineThreeSetEvaluator` 在 `on_judge_error='ungraded'` 下只要 `ungraded_count > 0`（全或部分 `ungraded`）即 Fail-Closed 返回 `pass_rate=None`、`passed_count=None`、`sample_size=len(cases)`，杜绝分母剔除绕过。
  - **[P2-2]** `_state_core` / `_state_adapters` / `_state_bridges` 统一 `utf-8-sig` 解码剥离 BOM，扩展错误信封识别（4xx/5xx `status`/`statusCode`+消息键、纯 `{"detail": str}`、`x-ndjson`/`ndjson`/`text/plain` 单行错误信封），并补齐 `StateStoreExperienceLibrary._decode_records` 的 `EvolveStateDecodeError` 防护。
  - **[P2-3]** `fetch_all` 将非空初始游标预置 `seen_cursors`，且 `save_cursor` 自身抛错时不再于 `finally` 重复提交。
  - **[P2-4]** `EvolveLlmRouter.complete` 对直传 `max_tokens`/`temperature`/`top_p` 与 `extra_body['top_p']` 执行严格范围校验，显式 `top_p=None` 自动剥离。
  - **[P2-6]** `_try_parse_fence_dict` 开启 `reraise_recursion=False`，覆盖围栏 JSON 递归回落边界。

### 变更
- 锁步升版至 `1.4.1`，对齐全部 5 条 `tidaltolabs-*` 依赖边界（`protocol`、`llm`、`core`、`eval` 及 optional `runtime`）至 `>=1.4.1,<2.0`，同步更新 `templates/Dockerfile.evolve` 默认版本至 `1.4.1`。

## [1.4.0] - 2026-12-30

### 新增与架构解耦（M54a / M54b）
- **存储无关两层窄端口与 A 刀 #1/#2 解耦**：完成 `trace_pool`、`trace_source`、`library`、`archive`、`control_plane`、`worker`、`epoch_git`、`llm_helpers` 与 `engine` 的窄端口与内存流解耦，补齐纯内存 `EvidenceReader` / `EvidenceSnapshot` 防泄密证据读取器；`engine.py` 精简并保持全源单文件 `< 800` LOC。
- **7 大内收核心模块**：
  - `env_config`：C98 环境变量集中解析、禁键零值回显与预算参数有限性校验。
  - `llm_router`：C98 路由网关（400 参数剥离、429 退避、504 降档、`Lock` 原子计账与 `charge_id` 防双计）。
  - `probe_runner`：C96/C97 只读阻断桩、夹具克隆回放与外部 `replay_interceptor` 透传尊重。
  - `evaluator`：C99/C89 三条内置硬规则短路、中性业务上下文包装、批量 JSON Judge 与默认 `on_judge_error='ungraded'`（严守 `None != 0`）。
  - `surgical_proposer`：共享诊断防双计、兼容 `EvidenceReader | Path`、`skill_trigger_required` 过滤、`always_on_max_chars` 预算保护与裁决标记词清洗。
  - `state_store`（含 `_state_core` / `_state_adapters` / `_state_bridges`）：C100 5 命名空间、4 种平权适配器、5 种纯内存桥接与 `copy_evolve_state` 通用迁移。
  - `app`：C101 `HostEvolveAdapter` 6 大薄扩展契约、`EvolveWorkerApp` 默认 `multipart` 上传与 `run_evolve_worker_cli` 退出码 `0/1/2/3/4`。

### 安全与性能加固（R12 四轮盲审全票 PASS）
- **严格 `O(n)` JSON / 围栏 / 防泄密扫描**：抽离 `_json_scan_helpers`（单遍 RFC 8259 局部状态机预标合法对象边界）、`_json_fence_index._FenceCloseIndex`（惰性单遍迭代式最大值线段树，`O(log k)` 围栏闭合查询）与 `_scan_helpers`（纯 `str.find("\\u")` 线性扫描替代二次方正则，支持前导 UTF-8 BOM 剥离、嵌套 JSON 字符串展开及 8 轮未收敛 fail-closed 拒收）。
- **单成员 gzip 严格校验**：新增 `_archive_gzip.StrictSingleGzipStream`，拒收尾随走私与 NUL 垃圾，严格追踪 trailer CRC32/ISIZE 与边界零产出尾随输入上限。
- **计账、隔离与契约边界修复**：完成 bundle 指纹与轮次 nonce 防撞键、`StateStoreExperienceLibrary` 全入口裁决标记词清洗、严格 CAS ETag 解析（拒绝空引号/弱 ETag）、全量 REST 客户端禁用重定向与同源校验、`delete_state` `If-Match`/404/200/412 对齐以及严禁 `split.diag` 为空时回落 `pool_cases` 防止三集泄漏；补齐 `tests/test_v140_r12_fixes.py` 等 4 套测试。

### 变更
- 锁步升版至 `1.4.0`，对齐全部 5 条 `tidaltolabs-*` 依赖边界（`protocol`、`llm`、`core`、`eval` 及 optional `runtime`）至 `>=1.4.0,<2.0`，同步更新 `templates/Dockerfile.evolve` 默认版本至 `1.4.0`。

## [1.3.2] - 2026-12-30

### 修复（P0）
- `extract_json_object` / `strip_think_blocks` 修复合法顶层或围栏 JSON 字符串内含 `<think>` 字面量时被误截断与吞字段问题；支持 `drop_unclosed=False`、自闭合 `<think/>` 零宽透传、排除 `<think-box>` 误匹配、属性引号内 `>` 与 `</think>` 安全跳过。
- 重写为感知 `<think>`、CommonMark 非 JSON 围栏（含反引号长度配对与 info string 反引号拦截）与 JSON 字符串转义的线性扫描器；以 `_build_brace_match_map` 与 `poison_positions` + `bisect_right` 消除未闭合 `{` 与嵌套非法对象 `raw_decode` 的 `O(n²)` 退化，全部 JSON 解析捕获 `RecursionError` 转受控 `ValueError`。

### 新增与加固（P1）
- `OpenAiCompatConfig` 新增可选 `service_tier`；`OpenAiCompatResponse` 新增 `reasoning_content`、`finish_reason` 与 `is_length_truncated`，`_handle_sse_line` 同步聚合 `str`/`list` 片段并兼容非流式 `application/json` 容错（严守 `max_response_bytes`）。
- `ProbeResult.replay_stats` 支持递归不可变冻结；仅在 `run_probe` 实际接受 `replay_interceptor` 形参且宿主未自填时自动回填；`sanitize_replay_stats` 执行严格白名单（`hit_rate ∈ [0,1]` 防溢出、`on_miss` 三值限定、`fixture_sha256` 64 位 hex 转小写、过滤后限 50 项、占位符不劈断、Markdown 防注入、丢弃未知键）；写入 `eval_summary`/`eval_report.json` 并在 `EVIDENCE.md` 追加 `## 离线录播回放统计` 小节。
- 新增并导出 `NETWORK_PRIVACY_TRACE_KEYS`（不改动既有敏感键常量）。
- 锁步对齐全部 5 条 `tidaltolabs-*` 依赖边界至 `>=1.3.2,<2.0` 及 `templates/Dockerfile.evolve` 默认版本至 `1.3.2`。

## [1.3.1] - 2026-12-30

### 新增

- **统一评估摘要与 `KEEP_BASE` 双终态对齐**：`ThreeSetEvaluation.to_dict()` 透传 `failure_breakdown` / `sample_notes`；新增 `_summary_helpers.py` 导出 `summarize_proposal_outcome`、`pick_best_candidate_eval`、`build_unified_eval_summary`、`format_failure_breakdown_markdown` 与 `build_token_breakdown`；`EvolveResult` 新增 `best_candidate_eval`，`KEEP_BASE` 双终态均统一产出含 `baseline`、`best_candidate`、`outcomes`、`token_breakdown` 的 `eval_summary`（同时保留原有 `selected_eval` 与顶层 `gatePassed` 兼容）。
- **并发门控与 Token 细项透传**：`EvolveConfig` 新增 `proposal_concurrency`（`=1` 严格按 `INV -> DOM` 串行，`>=2` 并发）；`EvolveStageEvent` 与归档 `eval_report.json` 统一透传 4 项 Token 细项（输入/输出/推理/缓存）。
- **提案解析与 OpenAI 兼容流式客户端**：新增 `proposal_helpers.py`（`SharedDiagnosisProposalGenerator`、`strip_think_blocks`、`extract_json_object`、`apply_surgical_prompt_edits`、`SurgicalReplaceBlock`、`SurgicalEditResult`）与 `llm_helpers.py`（`OpenAiCompatConfig`、`OpenAiCompatEvolveClient`、`OpenAiCompatResponse`，支持流式 SSE 解析、`reasoning_tokens` / `cached_tokens`、504/超时单次降档与 `charge_id` 防双计）。
- **样本池与冷启动安全回填**：新增 `trace_pool.py`（`TracePoolStore` 防软链/原子写/高信号淘汰、`split_three_sets` 永久互斥三集划分、`collect_with_backfill` 回填强制 `persist_cursor=False`）。
- **敏感键预设与回放再导出**：`trace_source.py` 导出 `DEFAULT_SENSITIVE_TRACE_KEYS` 与 `SQL_BI_FORBIDDEN_TRACE_KEYS`；包顶层再导出 `TraceToReplayFixtureBuilder` 与 `ReplayFixtureBuildResult`。

### 修复与加固（R10 三轮盲审）

- **流式记账与 SSRF 加固**（`llm_helpers.py`）：流式超时或 HTTP 504 降档重试及最终抛错前按 attempt 级 `charge_id` 记账局部 usage 与 `calls=1`，遇 `BudgetExceededError` 立即停止重试；校验 `timeout_sec` 为有限正数，强制 `follow_redirects=False` 并执行 `resp.url` 同源断言。
- **经验库防自锁自愈与域映射防回归**（`library.py`）：`ExperienceLibrary` 默认清洗裁决标记词，`rebuild_index()` 对 `INDEX.md` 全部插值字段执行清洗并以原子写入 + 防符号链接落盘；启用清洗时通过 `_heal_jsonl_file()` 原子重写自愈存量 `entries.jsonl`、`human_reviews.jsonl` 与 `no_entry_log.jsonl`；`_load_checkpoint_domain_index()` 仅跳过符号链接并校验目录名后以其作为可信领域映射，`record_human_review()` 校验缓存 `domain` 并非法回落 `general`。
- **路径安全、摘要清洗与敏感键扩展**（`trace_pool.py`、`_summary_helpers.py`、`trace_source.py`）：`TracePoolStore._assert_no_symlink()` 逐级校验目标与全部非系统白名单祖先目录且保留原始 `..` 分段；`build_archive_payloads()` 与 `summarize_proposal_outcome()` 透传 `extra_verdict_markers` 清洗并保留标准 Schema 键；`_sanitize_three_set_dict()` 对清洗后碰撞的 `failure_breakdown` 键改为累加计数；`DEFAULT_SENSITIVE_TRACE_KEYS` 增补 `client_secret`、`private_key`、`x_api_key`、`set_cookie`、`id_token`、`auth_token`、`session_id`、`dsn`、`raw_token`。

### 变更

- 锁步升版自身版本为 `1.3.1`（保持 `Development Status :: 5 - Production/Stable`）。
- 全部 `tidaltolabs-*` 依赖（含 `[runtime]` optional dependency）对齐稳定版下界 `>=1.3.1,<2.0`，同步更新 `templates/Dockerfile.evolve` 中 `EVOLVE_VERSION` 与 `EVAL_VERSION` 默认参数。

## [1.3.0] - 2026-12-29

### 正式版（GA）概述

`tidaltolabs-agent-evolve` 首个正式稳定版（`1.3.0`，`Development Status :: 5 - Production/Stable`），完整汇集 `v1.3.0-rc.1` 与 `v1.3.0-rc.2` 阶段能力并在 `ac44a1d` 上补齐跨时区游标与 multipart 归档上传：

- **Harness² 离线自进化引擎与工作区**：提供 `EvolveTarget`、`EvolveEngine`、`EvolveWorker` 与零凭据演练入口，支持 `INV` × `DOM` 双维并发提案、强制 `ShadowWriteInterceptor` + `EvolveBudgetGuard` Probe、证据合成与 `ThreeSetGate` 硬过滤；内置 `EpochGitWorkspace` 实现 0 历史按代归零工作 Git、原子 Checkpoint Commit 与 Tag；内置固定 6 项确定性 `.tar.gz` 归档打包与 TarSlip 防御。
- **跨代经验库与双向控制面闭环**：提供持久化 `ExperienceLibrary`（四态因果归因、`NO_ENTRY`、`record_human_review` 与 `INDEX.md` 动态重建），以及 `ControlPlaneClientConfig`、`RestReviewFeedbackSyncer`、`RestCheckpointPublisher` 与 `RestStageReporter`；拒收态（`KEEP_BASE`）完整上报 `overfit_suspected`、`eval_summary`、`gate_verdict` 与顶层 `gatePassed`，并双写 `timestamp` / `event_timestamp`。
- **租户隔离与安全加固**：全链路贯穿 `tenant_scope`（`validate_tenant_scope`、`tenants/<scope>/` 子树隔离），支持 `forbidden_keys` 大小写不敏感与分词归一化拦截、非规范 IPv4 SSRF 防绕过、`FileTraceCursorStore` symlink 校验与原子写入，以及流式有界响应读取。
- **录播回放集成**：`run_shadow_probe_tool_call` 与 `EvolveConfig` 集成可选 `ToolRecordReplayInterceptor`（`order=0` 影子写拦截优先于 `order=1` 录播回放）。

### 新增与修复（相对 `1.3.0-rc.2`）

- `control_plane.py`：`RestReviewFeedbackSyncer.sync` 新增 `_parse_utc_timestamp`，双方均可解析时按 UTC aware datetime 比较游标，兼容 `Z`/`z`/偏移量与无时区 ISO-8601 时间戳，否则回退原字符串比较并保留原始 `reviewed_at` 作为 `last_cursor`。
- `control_plane.py`：`RestCheckpointPublisher.register_checkpoint` 新增可选参数 `upload_mode: Literal["base64", "multipart"] = "base64"`；在 `multipart` 模式下校验参数值、剔除 `archiveBase64`、保留含 boundary 的 `Content-Type` 并基于 `exact_body_bytes` 计算 HMAC/鉴权头，维持同源断言、流式有界响应读取与 `data` 信封解包。

### 变更

- 锁步切正自身版本为 `1.3.0`，包分类器由 `Development Status :: 4 - Beta` 升为 `Development Status :: 5 - Production/Stable`。
- 全部 `tidaltolabs-*` 依赖（含 `[runtime]` optional dependency）对齐稳定版下界 `>=1.3.0,<2.0`，同步更新 `templates/Dockerfile.evolve` 默认版本参数。

## [1.3.0-rc.2] - 2026-12-29

### 新增

- `control_plane.py`：新增 `ControlPlaneClientConfig`、`RestCheckpointPublisher`、`RestReviewFeedbackSyncer` 与 `ReviewSyncResult`，支持 `EvolveWorker` 启动前审阅回执去重同步与晋升后 Checkpoint 幂等注册；`RestCheckpointPublisher` 双写顶层 `gatePassed`（与 `gate_verdict.passed` 对齐）并兼容解包 `response_wrapper` 的 `data` 信封。
- `worker.py`：`EvolveStageEvent` 扩充 `tenant_scope`、`app_version`、`app_base_commit`、`dataset_sha256`、`base_checkpoint_id`、`result_checkpoint_id`、`diag_score`、`regression_score`、`holdout_score`、`tool_error_rate`、`avg_steps`、`prompt_chars`、`overfit_suspected`、`archive_uri`、`archive_sha256`、`eval_summary` 共 16 个字段（完整对齐 `WorkerRunEventBody` 与遥测契约）。
- 租户隔离全链路：新增 `validate_tenant_scope` 并贯穿 `TraceCase`、`RestTraceSourceConfig`、`FileTraceCursorStore`、`EpochGitWorkspace`、`EvolveConfig` 与 `EvolveWorker`（`global` 保持既有路径布局兼容，非 `global` 隔离于 `tenants/<scope>/` 子树）。
- 录播回放集成：`EvolveConfig` 新增 `deny_tools` / `deny_predicate` / `replay_fixture` / `replay_on_miss` / `replay_ignore_keys`，`run_shadow_probe_tool_call` 集成可选 `ToolRecordReplayInterceptor`（`order=0` 影子写拦截优先于 `order=1` 录播回放）。

### 修复与加固

- `worker.py`：候选因过拟合或未达门禁被拒（`KEEP_BASE`）时，终态 `EvolveStageEvent` 仍完整填充 `overfit_suspected`、`eval_summary`、`gate_verdict` 与顶层 `gatePassed`；`RestStageReporter` 载荷同时保留 `timestamp` 与 `event_timestamp` 双写，支持 HMAC 鉴权并新增 `max_response_bytes`（默认 16 MiB）流式响应上限。
- `trace_source.py`：`RestTraceSourceConfig` 新增 `forbidden_keys` 敏感键拦截，升级为大小写不敏感与 `camelCase`/`kebab-case` 分词归一化匹配；`validate_internal_base_url` 拦截十六进制/八进制/十进制整数等非规范 IPv4 字面量（SSRF 防绕过）；`FileTraceCursorStore` 增加目标与父目录 symlink 校验，并改为 `tempfile.mkstemp` + `os.replace` 原子写入。

### 变更

- 锁步对齐自身版本与全部 `tidaltolabs-*` 依赖（含 `[runtime]` optional dependency）至 `>=1.3.0rc2,<2.0`，同步更新 `templates/Dockerfile.evolve` 默认版本参数。

## [1.3.0-rc.1] - 2026-12-29

### 新增

- 初始化独立子仓库 `TidaltoLabs/agent-evolve` 与 PEP 420 原生命名空间包 `tidaltolabs-agent-evolve`（核心零 `sqlalchemy` / `fastapi` / `agent-runtime` 依赖）。
- `target.py`：定义 `EvolveTarget` 协议、脱敏 `TraceCase`、工具契约摘要、强制挂载 `ShadowWriteInterceptor` 的本地 Probe 执行辅助函数及三集 Eval 数据模型。
- `trace_source.py`：实现 `RestTraceSource`，支持 Bearer / HMAC-SHA256 鉴权、分页游标断点续拉、429/5xx 指数退避重试与入站 `LeakageTripwire` 清洗。
- `epoch_git.py`：实现 `EpochGitWorkspace`，支持 `preflight()` 检查、换代自动归档旧工作 Git、重置 0 历史 Initial Commit、原子 Checkpoint Commit + Tag `ckpt/<id>` 及 `git apply --check` 校验 `.patch` 建议。
- `library.py`：实现跨代持久化 `ExperienceLibrary`，支持四态因果归因（`helped` / `hurt` / `no_observed_effect` / `confounded`）、`NO_ENTRY`、`record_human_review` 人工批注回流与轻量 `INDEX.md` 动态重建。
- `archive.py`：实现与 `agent-runtime` 完全互通的确定性固定 6 项 `.tar.gz` 归档打包、SHA-256 校验与 TarSlip 防御（核心零 `agent-runtime` 依赖）。
- `engine.py`：实现 `EvolveEngine`，包含 Filesystem-as-Context 证据树构建、`INV` × `DOM` 双维并发提案、强制 `ShadowWriteInterceptor` + `EvolveBudgetGuard` Probe、证据合成（`KEEP_BASE` 一等合法、零产出编辑标 UNSAFE、`SurfaceValidator` 失败带可操作错误重试一次）与 `ThreeSetGate` 硬过滤。
- `worker.py`：实现独立后台 `EvolveWorker`，支持阶段可观测回调/受鉴权 REST 上报及 `BudgetExceededError` 熔断标记 `budget_exceeded`。
- `demo.py`：提供零模型凭据端到端演练入口 `python -m tidaltolabs.agent_evolve.demo`。
- `templates/Dockerfile.evolve` 与 `templates/k8s-evolve-worker.yaml` 差分镜像及 K8s 部署参考模板。
- `.github/workflows/ci.yml`、`.github/workflows/release.yml` 与 `.github/scripts/release_check.py` CI、PyPI OIDC 发布、隔离冒烟及自动 GitHub Release 流水线。
