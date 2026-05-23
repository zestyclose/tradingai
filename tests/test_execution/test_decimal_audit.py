"""Step 6.10 — C10: Decimal precision audit test."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_AUDIT_SCRIPT = Path(__file__).parent.parent.parent / "scripts" / "audit_decimal.py"


def _load_audit_module():
    spec = importlib.util.spec_from_file_location("audit_decimal", _AUDIT_SCRIPT)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_decimal_throughout():
    """No float literals in financial variable assignments; no Decimal(float)."""
    mod = _load_audit_module()

    all_violations: list[tuple[Path, int, str]] = []

    for directory in (mod._EXECUTION_DIR, mod._STRATEGIES_DIR):
        if not directory.exists():
            continue
        for py_file in sorted(directory.glob("*.py")):
            if py_file.name.startswith("_"):
                continue
            violations, _ = mod.audit_file(py_file)
            for lineno, msg in violations:
                all_violations.append((py_file, lineno, msg))

    if all_violations:
        report = "\n".join(
            f"  {p.relative_to(mod._SRC_ROOT.parent)}:{ln}  {msg}"
            for p, ln, msg in all_violations
        )
        pytest.fail(f"Decimal audit violations:\n{report}")


def test_financial_dataclass_fields_are_decimal():
    """All @dataclass numeric financial fields use Decimal, not float."""
    mod = _load_audit_module()
    broker_iface = mod._EXECUTION_DIR / "broker_interface.py"
    assert broker_iface.exists(), "broker_interface.py not found"

    violations, _ = mod.audit_file(broker_iface)
    dataclass_violations = [v for v in violations if "Dataclass" in v[1]]

    assert not dataclass_violations, (
        f"Dataclass field type violations: {dataclass_violations}"
    )
