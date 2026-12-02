import ast
import re
from pathlib import Path

import pytest

from onyx.utils.variable_functionality import is_ee_available

REPO_ROOT = Path(__file__).resolve().parents[5]
UNCODE_BACKEND_DIR = REPO_ROOT / "onyx" / "backend" / "uncode"
UNCODE_WEB_DIR = REPO_ROOT / "onyx" / "web" / "src" / "uncode"
UNCODE_MODIFIED_PYTHON_FILES = (
    REPO_ROOT / "onyx" / "backend" / "onyx" / "utils" / "variable_functionality.py",
    REPO_ROOT / "onyx" / "backend" / "onyx" / "document_index" / "factory.py",
    REPO_ROOT / "onyx" / "backend" / "onyx" / "main.py",
    REPO_ROOT / "onyx" / "backend" / "onyx" / "server" / "auth_check.py",
    REPO_ROOT / "onyx" / "backend" / "onyx" / "setup.py",
    REPO_ROOT
    / "onyx"
    / "backend"
    / "onyx"
    / "background"
    / "celery"
    / "apps"
    / "app_base.py",
    REPO_ROOT
    / "onyx"
    / "backend"
    / "onyx"
    / "background"
    / "celery"
    / "apps"
    / "primary.py",
    REPO_ROOT / "onyx" / "backend" / "onyx" / "db" / "swap_index.py",
    REPO_ROOT / "onyx" / "backend" / "onyx" / "db" / "engine" / "sql_engine.py",
    REPO_ROOT / "onyx" / "backend" / "onyx" / "db" / "engine" / "async_sql_engine.py",
    REPO_ROOT
    / "onyx"
    / "backend"
    / "alembic"
    / "versions"
    / "u0004_uncode_fix_user_trigger.py",
    REPO_ROOT
    / "onyx"
    / "backend"
    / "onyx"
    / "natural_language_processing"
    / "search_nlp_models.py",
    REPO_ROOT
    / "onyx"
    / "backend"
    / "onyx"
    / "background"
    / "celery"
    / "tasks"
    / "docprocessing"
    / "tasks.py",
    REPO_ROOT
    / "onyx"
    / "backend"
    / "onyx"
    / "background"
    / "celery"
    / "tasks"
    / "beat_schedule.py",
    REPO_ROOT
    / "onyx"
    / "backend"
    / "onyx"
    / "background"
    / "celery"
    / "tasks"
    / "monitoring"
    / "tasks.py",
)
UNCODE_MODIFIED_WEB_FILES = (
    REPO_ROOT / "onyx" / "web" / "src" / "app" / "layout.tsx",
    REPO_ROOT / "onyx" / "web" / "src" / "proxy.ts",
    REPO_ROOT / "onyx" / "web" / "src" / "app" / "auth" / "create-account" / "page.tsx",
    REPO_ROOT / "onyx" / "web" / "src" / "app" / "auth" / "logout" / "route.ts",
    REPO_ROOT / "onyx" / "web" / "src" / "app" / "app" / "components" / "AppPopup.tsx",
    REPO_ROOT / "onyx" / "web" / "src" / "providers" / "IncognitoProvider.tsx",
    REPO_ROOT / "onyx" / "web" / "src" / "providers" / "UserProvider.tsx",
    REPO_ROOT / "onyx" / "web" / "src" / "lib" / "app" / "svcSS.ts",
    REPO_ROOT / "onyx" / "web" / "src" / "lib" / "banner" / "hooks.ts",
    REPO_ROOT / "onyx" / "web" / "src" / "lib" / "constants.ts",
    REPO_ROOT / "onyx" / "web" / "src" / "lib" / "languageModels" / "hooks.ts",
    REPO_ROOT / "onyx" / "web" / "src" / "lib" / "settings" / "hooks.ts",
    REPO_ROOT / "onyx" / "web" / "src" / "lib" / "settings" / "svcSS.ts",
    REPO_ROOT / "onyx" / "web" / "src" / "lib" / "users" / "hooks.ts",
    REPO_ROOT
    / "onyx"
    / "web"
    / "src"
    / "refresh-components"
    / "avatars"
    / "AgentAvatar.tsx",
)

BACKEND_DOCKERFILE = REPO_ROOT / "onyx" / "backend" / "Dockerfile.uncode"
WEB_DOCKERFILE = REPO_ROOT / "onyx" / "web" / "Dockerfile.uncode"

TS_EE_IMPORT_RE = re.compile(
    r"""(?:from\s+|import\s*\(\s*|require\s*\(\s*)["'](?:@/(?:app/)?ee(?:/|["'])|\.{1,2}/(?:.*/)?ee(?:/|["']))"""
)


def _find_python_ee_imports(py_file: Path) -> list[str]:
    source = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_file))
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            violations.extend(
                f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}: import {alias.name}"
                for alias in node.names
                if alias.name == "ee" or alias.name.startswith("ee.")
            )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "ee" or mod.startswith("ee."):
                violations.append(
                    f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}: from {mod} import ..."
                )
    return violations


def _find_ts_ee_imports(ts_file: Path) -> list[str]:
    content = ts_file.read_text(encoding="utf-8")
    violations: list[str] = []
    for lineno, line in enumerate(content.splitlines(), start=1):
        if TS_EE_IMPORT_RE.search(line):
            violations.append(
                f"{ts_file.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}"
            )
    return violations


@pytest.mark.parametrize("env_value", ["false", "FALSE", "False"])
def test_is_ee_available_returns_false_when_disabled_via_env(
    monkeypatch: pytest.MonkeyPatch, env_value: str
) -> None:
    monkeypatch.setenv("ENABLE_PAID_ENTERPRISE_EDITION_FEATURES", env_value)
    assert is_ee_available() is False


def test_uncode_backend_has_zero_ee_imports() -> None:
    targets: list[Path] = []
    if UNCODE_BACKEND_DIR.exists():
        targets.extend(sorted(UNCODE_BACKEND_DIR.rglob("*.py")))
    targets.extend(path for path in UNCODE_MODIFIED_PYTHON_FILES if path.exists())

    violations: list[str] = []
    for py_file in targets:
        violations.extend(_find_python_ee_imports(py_file))

    assert not violations, "Prohibited ee/ imports detected:\n" + "\n".join(violations)


def test_uncode_web_has_zero_ee_imports() -> None:
    targets: list[Path] = []
    if UNCODE_WEB_DIR.exists():
        for ext in ("*.ts", "*.tsx", "*.js", "*.jsx"):
            targets.extend(sorted(UNCODE_WEB_DIR.rglob(ext)))
    targets.extend(path for path in UNCODE_MODIFIED_WEB_FILES if path.exists())

    violations: list[str] = []
    for ts_file in targets:
        violations.extend(_find_ts_ee_imports(ts_file))

    assert not violations, "Prohibited web ee/ imports detected:\n" + "\n".join(
        violations
    )


def test_dockerfiles_uncode_enforce_ee_boundary() -> None:
    backend_content = BACKEND_DOCKERFILE.read_text(encoding="utf-8")
    assert "requirements/default.txt" in backend_content
    for line in backend_content.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        assert "ee.txt" not in stripped
        if stripped.upper().startswith("COPY "):
            assert "/app/ee" not in stripped
            assert not re.search(
                r"(?:^|\s|\./)(?:onyx/backend/)?ee(?:/|\s|$)", stripped
            )
    assert re.search(
        r'ENABLE_PAID_ENTERPRISE_EDITION_FEATURES\s*=\s*["\']?false["\']?',
        backend_content,
        re.IGNORECASE,
    )

    web_content = WEB_DOCKERFILE.read_text(encoding="utf-8")
    assert "rm -rf src/ee src/app/ee" in web_content
    assert re.search(
        r'ENABLE_PAID_ENTERPRISE_EDITION_FEATURES\s*=\s*["\']?false["\']?',
        web_content,
        re.IGNORECASE,
    )
    assert re.search(
        r'NEXT_PUBLIC_ENABLE_PAID_EE_FEATURES\s*=\s*["\']?false["\']?',
        web_content,
        re.IGNORECASE,
    )
