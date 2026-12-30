"""存储无关的演进状态对象窄端口、平权适配器与纯内存桥接层（严守 C100）。

契约与 `agent_runtime.evolve_state_ports` 完全鸭子兼容：
- 零 `sqlalchemy` / `fastapi` / `agent_runtime` / 云 SDK 依赖；
- 5 个标准命名空间：`experience_library` / `trace_cursor` / `trace_pool` / `review_cursor` / `epoch_meta`；
- 平权适配器（无强制默认）：`InMemory` / `File` / `Rest` / `ObjectStorage`；
- 桥接适配器遇 `EvolveStateConflictError` 在内存中合并重试 `<= 3` 次；
- 通用迁移 `copy_evolve_state` 无预设方向，内置体积与防泄密预检。
"""

from tidaltolabs.agent_evolve._state_adapters import (
    ObjectStorageEvolveStateStore,
    RestEvolveStateStore,
)
from tidaltolabs.agent_evolve._state_bridges import (
    StateStoreEpochState,
    StateStoreExperienceLibrary,
    StateStoreReviewSyncState,
    StateStoreTraceCursorStore,
    StateStoreTracePoolStore,
)
from tidaltolabs.agent_evolve._state_core import (
    DEFAULT_MAX_STATE_BYTES,
    HARD_MAX_STATE_BYTES,
    VALID_STATE_NAMESPACES,
    EvolveStateConflictError,
    EvolveStateDecodeError,
    EvolveStateError,
    EvolveStateLeakageError,
    EvolveStateNotFoundError,
    EvolveStateObject,
    EvolveStateStore,
    EvolveStateTooLargeError,
    FileEvolveStateStore,
    InMemoryEvolveStateStore,
    compute_state_sha256_and_etag,
    copy_evolve_state,
    effective_max_state_bytes,
    normalize_etag,
    scan_state_leak_markers,
    validate_state_namespace,
)

__all__ = [
    "DEFAULT_MAX_STATE_BYTES",
    "EvolveStateConflictError",
    "EvolveStateDecodeError",
    "EvolveStateError",
    "EvolveStateLeakageError",
    "EvolveStateNotFoundError",
    "EvolveStateObject",
    "EvolveStateStore",
    "EvolveStateTooLargeError",
    "FileEvolveStateStore",
    "HARD_MAX_STATE_BYTES",
    "InMemoryEvolveStateStore",
    "ObjectStorageEvolveStateStore",
    "RestEvolveStateStore",
    "StateStoreEpochState",
    "StateStoreExperienceLibrary",
    "StateStoreReviewSyncState",
    "StateStoreTraceCursorStore",
    "StateStoreTracePoolStore",
    "VALID_STATE_NAMESPACES",
    "compute_state_sha256_and_etag",
    "copy_evolve_state",
    "effective_max_state_bytes",
    "normalize_etag",
    "scan_state_leak_markers",
    "validate_state_namespace",
]
