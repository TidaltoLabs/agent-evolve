"""演进 Worker 最小权限环境变量检查与强类型配置加载器（C98）。"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from tidaltolabs.agent_core.checkpoint import validate_runtime_key

from tidaltolabs.agent_evolve.target import validate_tenant_scope
from tidaltolabs.agent_evolve.trace_source import AuthMode, validate_internal_base_url

DEFAULT_FORBIDDEN_ENV_KEYS: frozenset[str] = frozenset(
    {
        "DATABASE_URL",
        "DB_URL",
        "DB_DSN",
        "DB_PASSWORD",
        "SQLALCHEMY_DATABASE_URI",
        "SQLALCHEMY_URL",
        "POSTGRES_URL",
        "POSTGRES_DSN",
        "POSTGRES_PASSWORD",
        "PGPASSWORD",
        "PGHOST",
        "PGUSER",
        "MYSQL_URL",
        "MYSQL_DSN",
        "MYSQL_PASSWORD",
        "REDIS_URL",
        "REDIS_PASSWORD",
        "MONGO_URL",
        "MONGODB_URI",
        "SQLITE_PATH",
        "JWT_SECRET",
        "SESSION_SECRET",
        "APP_SECRET_KEY",
    }
)

DEFAULT_FORBIDDEN_ENV_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r".*(?:^|_)DATABASE_(?:URL|URI|DSN)$"),
    re.compile(r".*(?:^|_)DB_(?:URL|URI|DSN|PASSWORD)$"),
    re.compile(r".*(?:^|_)SQLALCHEMY_(?:DATABASE_)?(?:URL|URI)$"),
    re.compile(
        r".*(?:^|_)(?:PG|POSTGRES|POSTGRESQL|MYSQL|MONGO|MONGODB|REDIS|SQLITE)_?(?:PASSWORD|DSN|URI|URL)$"
    ),
    re.compile(r"^(?:PGHOST|PGUSER)$"),
)


class ForbiddenEnvironmentError(ValueError):
    """检测到 Worker 最小权限边界禁止注入的环境变量（严禁回显任何变量值）。"""

    def __init__(self, forbidden_keys: Sequence[str]) -> None:
        sorted_keys = tuple(sorted({str(k) for k in forbidden_keys if str(k)}))
        self.forbidden_keys = sorted_keys
        joined = ", ".join(sorted_keys)
        super().__init__(f"检测到禁止注入 EvolveWorker 的环境变量键名（值已脱敏）: {joined}")


def assert_no_forbidden_env(
    environ: Mapping[str, str] | None = None,
    *,
    extra_keys: Sequence[str] = (),
    allowed_keys: Sequence[str] = (),
    patterns: Sequence[str | re.Pattern[str]] | None = None,
) -> None:
    """校验当前或指定环境变量映射不含生产直连凭据键名（仅报告键名，零值回显）。

    - 支持通过 `allowed_keys` 显式放行合法直连键名；
    - 仅拦截取值非空（`strip()` 后非空）的违禁变量，避免空占位符误伤；
    - 可选 `extra_keys` / `patterns` 供业务宿主按最小权限策略扩展。
    """
    env = os.environ if environ is None else environ
    allowed = frozenset(k.strip().upper() for k in allowed_keys if isinstance(k, str) and k.strip())
    banned_exact = DEFAULT_FORBIDDEN_ENV_KEYS | frozenset(
        k.strip().upper() for k in extra_keys if isinstance(k, str) and k.strip()
    )
    compiled_patterns: tuple[re.Pattern[str], ...]
    if patterns is None:
        compiled_patterns = DEFAULT_FORBIDDEN_ENV_PATTERNS
    else:
        compiled_patterns = tuple(
            p if isinstance(p, re.Pattern) else re.compile(p) for p in patterns
        )

    violations: list[str] = []
    for raw_key, raw_val in env.items():
        if not isinstance(raw_key, str):
            continue
        upper_key = raw_key.strip().upper()
        if not upper_key or upper_key in allowed:
            continue
        if raw_val is None or not str(raw_val).strip():
            continue
        if upper_key in banned_exact or any(pat.fullmatch(upper_key) for pat in compiled_patterns):
            violations.append(raw_key)

    if violations:
        raise ForbiddenEnvironmentError(violations)


def _parse_bool(raw: str | None, *, default: bool = False) -> bool:
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"非法布尔配置值: {raw!r}")


def _parse_optional_int(raw: str | None, *, name: str, minimum: int = 0) -> int | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须为整数") from exc
    if value < minimum:
        raise ValueError(f"环境变量 {name} 必须 >= {minimum}")
    return value


def _parse_optional_float(
    raw: str | None,
    *,
    name: str,
    minimum: float = 0.0,
    maximum: float | None = None,
    exclusive_min: bool = False,
) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须为浮点数") from exc
    if not math.isfinite(value):
        raise ValueError(f"环境变量 {name} 必须为有限浮点数")
    if exclusive_min:
        if value <= minimum:
            raise ValueError(f"环境变量 {name} 必须 > {minimum}")
    elif value < minimum:
        raise ValueError(f"环境变量 {name} 必须 >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"环境变量 {name} 必须 <= {maximum}")
    return value


@dataclass(frozen=True, kw_only=True)
class EvolveEnvSettings:
    """从受控环境变量解析后的强类型 EvolveWorker 配置（敏感凭据 `repr=False`）。"""

    runtime_key: str = ""
    tenant_scope: str = "global"
    control_plane_base_url: str = ""
    trace_api_url: str = ""
    report_api_url: str = ""
    auth_mode: AuthMode = "bearer"
    auth_token: str = field(default="", repr=False)
    hmac_secret: str = field(default="", repr=False)
    hmac_key_id: str = "evolve-worker"
    allow_insecure_http: bool = False
    strong_llm_base_url: str = ""
    strong_llm_model: str = ""
    strong_llm_api_key: str = field(default="", repr=False)
    strong_llm_max_tokens: int | None = None
    diagnoser_max_tokens: int | None = None
    proposer_max_tokens: int | None = None
    judge_max_tokens: int | None = None
    probe_llm_base_url: str = ""
    probe_llm_model: str = ""
    probe_llm_api_key: str = field(default="", repr=False)
    probe_max_tokens: int | None = None
    probe_temperature: float | None = None
    probe_top_p: float | None = None
    max_tokens: int | None = 200_000
    max_usd: float | None = 5.0
    max_calls: int | None = 200
    sample_per_set: int = 10
    max_cases: int | None = None
    min_new_cases: int = 1
    min_pool_size: int = 0
    upload_mode: Literal["base64", "multipart"] = "multipart"
    checkpoint_id: str = ""

    def __post_init__(self) -> None:
        if self.runtime_key:
            validate_runtime_key(self.runtime_key)
        validate_tenant_scope(self.tenant_scope)
        if self.auth_mode not in ("bearer", "hmac"):
            raise ValueError(f"EVOLVE_AUTH_MODE 仅支持 'bearer' 或 'hmac'，实际为: {self.auth_mode!r}")
        if self.upload_mode not in ("base64", "multipart"):
            raise ValueError(f"EVOLVE_UPLOAD_MODE 仅支持 'base64' 或 'multipart'，实际为: {self.upload_mode!r}")
        for label, url in (
            ("EVOLVE_CONTROL_PLANE_URL", self.control_plane_base_url),
            ("EVOLVE_TRACE_API_URL", self.trace_api_url),
            ("EVOLVE_REPORT_API_URL", self.report_api_url),
            ("EVOLVE_STRONG_LLM_BASE_URL", self.strong_llm_base_url),
            ("EVOLVE_PROBE_LLM_BASE_URL", self.probe_llm_base_url),
        ):
            if url:
                try:
                    validate_internal_base_url(url, allow_insecure_http=self.allow_insecure_http)
                except ValueError as exc:
                    raise ValueError(f"{label} 校验失败: {exc}") from exc
        for name, tok in (
            ("EVOLVE_STRONG_LLM_MAX_TOKENS", self.strong_llm_max_tokens),
            ("EVOLVE_DIAGNOSER_MAX_TOKENS", self.diagnoser_max_tokens),
            ("EVOLVE_PROPOSER_MAX_TOKENS", self.proposer_max_tokens),
            ("EVOLVE_JUDGE_MAX_TOKENS", self.judge_max_tokens),
            ("EVOLVE_PROBE_MAX_TOKENS", self.probe_max_tokens),
        ):
            if tok is not None and (isinstance(tok, bool) or not isinstance(tok, int) or tok < 1):
                raise ValueError(f"{name} 必须为 >= 1 的非布尔整数")
        if self.probe_temperature is not None and (
            isinstance(self.probe_temperature, bool)
            or not isinstance(self.probe_temperature, (int, float))
            or not math.isfinite(self.probe_temperature)
            or not (0.0 <= float(self.probe_temperature) <= 2.0)
        ):
            raise ValueError("EVOLVE_PROBE_TEMPERATURE 必须为有限数值且位于 [0.0, 2.0]")
        if self.probe_top_p is not None and (
            isinstance(self.probe_top_p, bool)
            or not isinstance(self.probe_top_p, (int, float))
            or not math.isfinite(self.probe_top_p)
            or not (0.0 < float(self.probe_top_p) <= 1.0)
        ):
            raise ValueError("EVOLVE_PROBE_TOP_P 必须为有限数值且位于 (0.0, 1.0]")


def load_evolve_env_config(
    environ: Mapping[str, str] | None = None,
    *,
    extra_forbidden_keys: Sequence[str] = (),
    allowed_keys: Sequence[str] = (),
    forbidden_patterns: Sequence[str | re.Pattern[str]] | None = None,
    check_forbidden: bool = True,
) -> EvolveEnvSettings:
    """执行最小权限环境校验并加载 `EvolveEnvSettings`。"""
    env = os.environ if environ is None else environ
    if check_forbidden:
        assert_no_forbidden_env(
            env,
            extra_keys=extra_forbidden_keys,
            allowed_keys=allowed_keys,
            patterns=forbidden_patterns,
        )

    raw_auth_mode = env.get("EVOLVE_AUTH_MODE", "bearer").strip().lower() or "bearer"
    if raw_auth_mode not in ("bearer", "hmac"):
        raise ValueError(f"EVOLVE_AUTH_MODE 仅支持 'bearer' 或 'hmac'，实际为: {raw_auth_mode!r}")
    auth_mode: AuthMode = "hmac" if raw_auth_mode == "hmac" else "bearer"

    raw_upload = env.get("EVOLVE_UPLOAD_MODE", "multipart").strip().lower() or "multipart"
    if raw_upload not in ("base64", "multipart"):
        raise ValueError(f"EVOLVE_UPLOAD_MODE 仅支持 'base64' 或 'multipart'，实际为: {raw_upload!r}")
    upload_mode: Literal["base64", "multipart"] = "base64" if raw_upload == "base64" else "multipart"

    cp_url = env.get("EVOLVE_CONTROL_PLANE_URL", "").strip()
    trace_url = env.get("EVOLVE_TRACE_API_URL", "").strip() or cp_url
    report_url = env.get("EVOLVE_REPORT_API_URL", "").strip() or cp_url

    max_tokens = _parse_optional_int(env.get("EVOLVE_MAX_TOKENS"), name="EVOLVE_MAX_TOKENS", minimum=1)
    max_usd = _parse_optional_float(env.get("EVOLVE_MAX_USD"), name="EVOLVE_MAX_USD", minimum=0.0)
    max_calls = _parse_optional_int(env.get("EVOLVE_MAX_CALLS"), name="EVOLVE_MAX_CALLS", minimum=1)
    sample_per_set = _parse_optional_int(env.get("EVOLVE_SAMPLE_PER_SET"), name="EVOLVE_SAMPLE_PER_SET", minimum=0)
    max_cases = _parse_optional_int(env.get("EVOLVE_MAX_CASES"), name="EVOLVE_MAX_CASES", minimum=1)
    min_new_cases = _parse_optional_int(env.get("EVOLVE_MIN_NEW_CASES"), name="EVOLVE_MIN_NEW_CASES", minimum=0)
    min_pool_size = _parse_optional_int(env.get("EVOLVE_MIN_POOL_SIZE"), name="EVOLVE_MIN_POOL_SIZE", minimum=0)
    strong_max_tokens = _parse_optional_int(
        env.get("EVOLVE_STRONG_LLM_MAX_TOKENS"), name="EVOLVE_STRONG_LLM_MAX_TOKENS", minimum=1
    )
    diagnoser_max_tokens = _parse_optional_int(
        env.get("EVOLVE_DIAGNOSER_MAX_TOKENS"), name="EVOLVE_DIAGNOSER_MAX_TOKENS", minimum=1
    )
    proposer_max_tokens = _parse_optional_int(
        env.get("EVOLVE_PROPOSER_MAX_TOKENS"), name="EVOLVE_PROPOSER_MAX_TOKENS", minimum=1
    )
    judge_max_tokens = _parse_optional_int(
        env.get("EVOLVE_JUDGE_MAX_TOKENS"), name="EVOLVE_JUDGE_MAX_TOKENS", minimum=1
    )
    probe_max_tokens = _parse_optional_int(
        env.get("EVOLVE_PROBE_MAX_TOKENS"), name="EVOLVE_PROBE_MAX_TOKENS", minimum=1
    )
    probe_temperature = _parse_optional_float(
        env.get("EVOLVE_PROBE_TEMPERATURE"), name="EVOLVE_PROBE_TEMPERATURE", minimum=0.0, maximum=2.0
    )
    probe_top_p = _parse_optional_float(
        env.get("EVOLVE_PROBE_TOP_P"),
        name="EVOLVE_PROBE_TOP_P",
        minimum=0.0,
        maximum=1.0,
        exclusive_min=True,
    )

    return EvolveEnvSettings(
        runtime_key=env.get("EVOLVE_RUNTIME_KEY", "").strip(),
        tenant_scope=env.get("EVOLVE_TENANT_SCOPE", "global").strip() or "global",
        control_plane_base_url=cp_url,
        trace_api_url=trace_url,
        report_api_url=report_url,
        auth_mode=auth_mode,
        auth_token=env.get("EVOLVE_AUTH_TOKEN", ""),
        hmac_secret=env.get("EVOLVE_HMAC_SECRET", ""),
        hmac_key_id=env.get("EVOLVE_HMAC_KEY_ID", "evolve-worker").strip() or "evolve-worker",
        allow_insecure_http=_parse_bool(env.get("EVOLVE_ALLOW_INSECURE_HTTP"), default=False),
        strong_llm_base_url=env.get("EVOLVE_STRONG_LLM_BASE_URL", "").strip(),
        strong_llm_model=env.get("EVOLVE_STRONG_LLM_MODEL", "").strip(),
        strong_llm_api_key=env.get("EVOLVE_STRONG_LLM_API_KEY", ""),
        strong_llm_max_tokens=strong_max_tokens,
        diagnoser_max_tokens=diagnoser_max_tokens,
        proposer_max_tokens=proposer_max_tokens,
        judge_max_tokens=judge_max_tokens,
        probe_llm_base_url=env.get("EVOLVE_PROBE_LLM_BASE_URL", "").strip(),
        probe_llm_model=env.get("EVOLVE_PROBE_LLM_MODEL", "").strip(),
        probe_llm_api_key=env.get("EVOLVE_PROBE_LLM_API_KEY", ""),
        probe_max_tokens=probe_max_tokens,
        probe_temperature=probe_temperature,
        probe_top_p=probe_top_p,
        max_tokens=200_000 if max_tokens is None else max_tokens,
        max_usd=5.0 if max_usd is None else max_usd,
        max_calls=200 if max_calls is None else max_calls,
        sample_per_set=10 if sample_per_set is None else sample_per_set,
        max_cases=max_cases,
        min_new_cases=1 if min_new_cases is None else min_new_cases,
        min_pool_size=0 if min_pool_size is None else min_pool_size,
        upload_mode=upload_mode,
        checkpoint_id=env.get("EVOLVE_CHECKPOINT_ID", "").strip(),
    )


__all__ = [
    "DEFAULT_FORBIDDEN_ENV_KEYS",
    "DEFAULT_FORBIDDEN_ENV_PATTERNS",
    "EvolveEnvSettings",
    "ForbiddenEnvironmentError",
    "assert_no_forbidden_env",
    "load_evolve_env_config",
]
