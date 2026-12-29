# Changelog

本文件记录 `tidaltolabs-agent-evolve` 的重要变更，遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 与语义化版本规范（PEP 440 预发布映射）。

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
