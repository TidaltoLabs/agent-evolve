# tidaltolabs-agent-evolve

`tidaltolabs-agent-evolve` 是 TidaltoLabs `agent-kit`（`v1.3.0`）的独立离线 **Harness² 自进化引擎** 子仓库（PEP 420 原生命名空间包，`src/tidaltolabs/` 下严禁放置 `__init__.py`）。

## 核心设计原则

- **无表微内核与纯净核心依赖**：核心依赖仅包含 `httpx`、`PyYAML` 及 `tidaltolabs-agent-protocol` / `agent-llm` / `agent-core` / `agent-eval`，**绝不包含** `sqlalchemy`、`fastapi`、`agent-runtime` 或重型 ML 依赖（可选 `[server]` / `[runtime]` extra 按需安装）。
- **双 Git 物理隔离与按代归零（`EpochGitWorkspace`）**：锚定 `app_version` + `app_base_commit`；每次业务发版换代先将旧工作 Git 打包归档至 `archives/<runtime_key>/<old_epoch>/`，再初始化 **0 历史 Initial Commit**（`git rev-list --count HEAD == 1`）。
- **跨代持久化经验库（`ExperienceLibrary`）**：独立存放在 `persistent/<runtime_key>/library/<domain>/`，换代字节级零丢失；支持四态因果反思（`helped` / `hurt` / `no_observed_effect` / `confounded`）、`NO_ENTRY` 与人工审批/驳回批注回流，并动态重建轻量 `INDEX.md`。
- **三重安全防护**：
  1. `SurfaceSpec.read_allowlist` + `LeakageTripwire` 约束 Filesystem-as-Context 证据树与入站 Trace；
  2. 本地 Probe 强制挂载 `ShadowWriteInterceptor`（非 `ToolRiskLevel.READ` 工具 100% 拦截）；
  3. 全程受 `EvolveBudgetGuard` 硬上限守卫，超限立即熔断并上报 `budget_exceeded`。
- **确定性三集门禁与自包含归档**：候选通过 `SurfaceValidator`（失败带可操作错误重试一次）与 `ThreeSetGate` 硬过滤后，产出固定 6 项 `.tar.gz` 归档包（`manifest.json`、`surface/`、`patches/`、`eval_report.json`、`EVIDENCE.md`、`checksums.sha256`），防 TarSlip 且与 `agent-runtime` 归档规范完全互通。

## 快速演练（零模型凭据）

```bash
python -m tidaltolabs.agent_evolve.demo
```

## 差分镜像与独立 Worker 部署

参考模板位于：

- `templates/Dockerfile.evolve`：`FROM ${BASE_APP_IMAGE}` 增量镜像模板（仅安装 `tidaltolabs-agent-evolve`、`tidaltolabs-agent-eval` 与 `git`）
- `templates/k8s-evolve-worker.yaml`：独立后台 Worker K8s 部署与持久卷参考清单

## 本地校验

```bash
pytest --cov=tidaltolabs.agent_evolve --cov-fail-under=85
ruff check src tests
mypy --strict src
```

## 发布说明

本仓库已内置 `.github/workflows/publish.yml`（PyPI OIDC Trusted Publishers + PEP 740 `attestations: true` 模板）。远端仓库 `TidaltoLabs/agent-evolve` 建立后，在 PyPI 后台绑定 Trusted Publisher 即可开箱即用。

## 许可证

Apache-2.0
