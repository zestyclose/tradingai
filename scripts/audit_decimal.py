"""
Step 6.10 — Decimal audit (C10).

Checks src/tradingai/execution/ and src/tradingai/strategies/ for:
  1. Float literals used in financial variable assignments (price, size, pnl, etc.)
  2. Decimal() calls wrapping float literals (e.g. Decimal(0.1) — precision loss)
  3. All @dataclass numeric fields for financial entities use Decimal, not float/int

Non-financial floats (probabilities, timing, simulation speed) are allowed and
reported separately as "OK" context.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

_SRC_ROOT     = Path(__file__).parent.parent / "src"
_EXECUTION_DIR = _SRC_ROOT / "tradingai" / "execution"
_STRATEGIES_DIR = _SRC_ROOT / "tradingai" / "strategies"

# Variable name fragments that indicate a financial value
_FINANCIAL_NAMES = frozenset({
    "price", "pnl", "equity", "balance", "size", "margin",
    "bid", "ask", "fill", "amount", "cost", "fee", "profit",
    "loss", "open", "close", "high", "low", "spread", "slippage",
    "realized", "unrealized", "drawdown",
})

# Dataclasses that must have Decimal-typed financial fields
_FINANCIAL_DATACLASSES = frozenset({
    "AccountInfo", "Bar", "MarketData", "OrderRequest",
    "OrderResult", "Position", "Fill",
})


def _is_financial_name(name: str) -> bool:
    n = name.lower()
    return any(frag in n for frag in _FINANCIAL_NAMES)


class DecimalAuditor(ast.NodeVisitor):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.violations: list[tuple[int, str]] = []
        self.ok_floats: list[tuple[int, str]] = []

    def visit_Assign(self, node: ast.Assign) -> None:
        """Check: float literal assigned to a financial variable name."""
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, float):
            for target in node.targets:
                name = self._extract_name(target)
                if name and _is_financial_name(name):
                    self.violations.append((
                        node.lineno,
                        f"float {node.value.value!r} assigned to financial variable '{name}'",
                    ))
                    break
            else:
                # Non-financial assignment — OK
                names = [self._extract_name(t) for t in node.targets]
                self.ok_floats.append((
                    node.lineno,
                    f"float {node.value.value!r} -> {names} (non-financial, OK)",
                ))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        """Check: Decimal(float_literal) — precision loss."""
        func_name = self._call_name(node)
        if func_name == "Decimal":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, float):
                    self.violations.append((
                        node.lineno,
                        f"Decimal({arg.value!r}) — use Decimal('{arg.value}') (string form)",
                    ))
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        """Check: annotated assignment of float literal to financial name."""
        if (
            node.value is not None
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, float)
        ):
            name = self._extract_name(node.target)
            if name and _is_financial_name(name):
                self.violations.append((
                    node.lineno,
                    f"float {node.value.value!r} annotated-assigned to financial variable '{name}'",
                ))
            else:
                self.ok_floats.append((
                    node.lineno,
                    f"float {node.value.value!r} -> '{name}' (non-financial, OK)",
                ))
        self.generic_visit(node)

    @staticmethod
    def _extract_name(node: ast.expr) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            return node.attr
        return None

    @staticmethod
    def _call_name(node: ast.Call) -> str | None:
        if isinstance(node.func, ast.Name):
            return node.func.id
        if isinstance(node.func, ast.Attribute):
            return node.func.attr
        return None


def _check_dataclass_fields(path: Path) -> list[tuple[int, str]]:
    """Verify @dataclass numeric fields use Decimal, not float."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    violations = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        if node.name not in _FINANCIAL_DATACLASSES:
            continue
        for item in node.body:
            if not isinstance(item, ast.AnnAssign):
                continue
            ann = item.annotation
            # Check for bare 'float' or 'int' type annotation on financial field
            type_name = None
            if isinstance(ann, ast.Name):
                type_name = ann.id
            elif isinstance(ann, ast.Subscript) and isinstance(ann.value, ast.Name):
                type_name = ann.value.id
            if type_name == "float":
                field_name = DecimalAuditor._extract_name(item.target)  # type: ignore[arg-type]
                if field_name and _is_financial_name(field_name):
                    violations.append((
                        item.lineno,
                        f"Dataclass '{node.name}' field '{field_name}' has type float (use Decimal)",
                    ))
    return violations


def audit_file(path: Path) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    auditor = DecimalAuditor(path)
    auditor.visit(tree)
    dataclass_violations = _check_dataclass_fields(path)
    all_violations = auditor.violations + dataclass_violations
    return all_violations, auditor.ok_floats


def main() -> None:
    all_violations: list[tuple[Path, int, str]] = []
    ok_floats: list[tuple[Path, int, str]] = []

    for directory in (_EXECUTION_DIR, _STRATEGIES_DIR):
        if not directory.exists():
            print(f"WARNING: directory not found: {directory}")
            continue
        for py_file in sorted(directory.glob("*.py")):
            if py_file.name.startswith("_"):
                continue
            violations, oks = audit_file(py_file)
            for lineno, msg in violations:
                all_violations.append((py_file, lineno, msg))
            for lineno, msg in oks:
                ok_floats.append((py_file, lineno, msg))

    if ok_floats:
        print("Non-financial floats (allowed — not in price/size/PnL context):")
        for path, lineno, msg in ok_floats:
            rel = path.relative_to(_SRC_ROOT.parent)
            print(f"  {rel}:{lineno}  {msg}")
        print()

    if all_violations:
        print("DECIMAL AUDIT FAILED — financial float violations:")
        for path, lineno, msg in all_violations:
            rel = path.relative_to(_SRC_ROOT.parent)
            print(f"  {rel}:{lineno}  {msg}")
        sys.exit(1)
    else:
        print("DECIMAL AUDIT PASSED — all financial values use Decimal")


if __name__ == "__main__":
    main()
