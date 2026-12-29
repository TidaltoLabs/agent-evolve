# Changelog

本文件记录 `tidaltolabs-agent-evolve` 的重要变更，遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 与语义化版本规范（PEP 440 预发布映射）。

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
