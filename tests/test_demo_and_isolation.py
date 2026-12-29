"""demo 端到端演练、PEP 420 与最小依赖隔离检查测试。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from tidaltolabs.agent_evolve.demo import run_demo


async def test_demo_end_to_end() -> None:
    """零模型凭据端到端演练必须完整通过全部断言。"""
    report = await run_demo()
    assert report["status"] == "ok"
    assert report["decision"] == "PROMOTE_CANDIDATE"
    assert report["write_side_effects"] == 0
    assert report["archive_verified"] is True
    assert report["epoch2_commit_count"] == 1
    assert report["library_files_preserved"] >= 3


def test_pep420_and_zero_forbidden_imports() -> None:
    """严守 PEP 420（无 src/tidaltolabs/__init__.py）且导入零加载重依赖。"""
    repo_root = Path(__file__).resolve().parent.parent
    assert not (repo_root / "src" / "tidaltolabs" / "__init__.py").exists()

    code = (
        "import sys; import tidaltolabs.agent_evolve; "
        "banned = [m for m in ('sqlalchemy', 'fastapi', 'uvicorn', 'tidaltolabs.agent_runtime') "
        "if m in sys.modules or any(k.startswith(m + '.') for k in sys.modules)]; "
        "assert not banned, f'forbidden imports loaded: {banned}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
