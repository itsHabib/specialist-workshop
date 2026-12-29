"""Seal a local contract before writing an implementation, then replay it.

    python3 -m workshop.contract_lock seal contract.py
    python3 -m workshop.contract_lock verify contract.py --impl impl.py --target impl.py:solve --pin SHA
    python3 -m workshop.contract_lock verify contract.py --impl impl.mjs --cmd node impl.mjs

Keep the lock with the reviewer. Its digest detects drift, but anyone who can
replace both the contract and the lock can reseal. Import local helpers at
module scope. Declare other inputs in CONTRACT_FILES (relative to the module)
or pass --contract-file. Python code runs with caller privileges. The scanner
and separate target process do not sandbox the implementation.
"""

from __future__ import annotations

import argparse
import ast
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import hashlib
import io
import json
import marshal
import math
import os
from pathlib import Path
import random
import re
import runpy
import subprocess
import sys
import tokenize
from types import MappingProxyType, SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

if __package__:
    from ._platform import atomic_writer
else:  # Preserve direct execution with python workshop/contract_lock.py.
    from _platform import atomic_writer

_SCHEMA = "specialist-workshop/contract-lock-v1"
_DEFAULT_LOCK = ".contract-lock.json"


class ContractVacuityError(ValueError):
    """Too few generated cases satisfied the precondition."""

    def __init__(self, message: str, bom: VerificationBOM | None = None):
        super().__init__(message)
        self.bom = bom


class WeakContractError(ValueError):
    """The contract did not distinguish every planted defect."""


class ContractTamperError(ValueError):
    """The lock, source or contract identity changed."""


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _integer(value: int, name: str, minimum: int | None = None) -> None:
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f"invalid {name}: {value!r}")


def _strings(values: Sequence[str], name: str, *, nonempty: bool = True) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, Sequence) or not all(
        isinstance(value, str) and (value.strip() or not nonempty) for value in values
    ):
        raise ValueError(f"invalid sequence of strings for {name}")
    return tuple(values)


@dataclass(frozen=True)
class SubprocessTarget:
    """Send {"case": ...} on stdin (or as one argument), receive {"output": ...}."""

    cmd: Sequence[str]
    timeout: float = 10.0
    use_argv: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "cmd", _strings(self.cmd, "cmd"))
        if not self.cmd or type(self.use_argv) is not bool:
            raise ValueError("expected a nonempty command and boolean use_argv")
        if (isinstance(self.timeout, bool) or not isinstance(self.timeout, (int, float))
                or not math.isfinite(self.timeout) or self.timeout <= 0):
            raise ValueError("timeout must be positive and finite")

    def __call__(self, case: Any) -> Any:
        payload = _json({"case": case})
        result = subprocess.run(
            [*self.cmd, payload] if self.use_argv else self.cmd,
            input="" if self.use_argv else payload,
            capture_output=True, encoding="utf-8", timeout=self.timeout, check=True,
        )
        response = json.loads(result.stdout)
        if not isinstance(response, dict) or "output" not in response:
            raise ValueError("target must return a JSON object containing output")
        _json(response)
        return response["output"]


# Keep the target's imports, process exits and Python state out of the judge.
# The only accepted response is a single JSON object on stdout.
_PYTHON_TARGET = """
import json, os, runpy, sys
path, name, unpack = sys.argv[1:]
sys.path.append(os.path.dirname(os.path.abspath(path)))
case = json.load(sys.stdin)["case"]
fn = runpy.run_path(path)[name]
output = fn(*case) if unpack == "1" else fn(case)
print(json.dumps({"output": output}, allow_nan=False))
"""


@dataclass(frozen=True)
class ContractSpec:
    contract_id: str
    requires: Callable[[Any], bool]
    ensures: Callable[[Any, Any], bool | tuple[bool, str]]
    generate_case: Callable[[random.Random, int], Any]
    mutants: Mapping[str, Callable[..., Any]]
    forbidden_literals: Sequence[str] = ()
    edge_cases: Sequence[Any] = ()
    source_path: Path | None = None
    contract_files: Sequence[Path] = ()
    unpack_args: bool = False
    examples: Mapping[str, tuple[Any, Any]] = field(default_factory=dict)
    seed: int = 0
    cases: int = 250
    min_valid_witnesses: int = 50

    def __post_init__(self) -> None:
        _strings((self.contract_id,), "CONTRACT_ID")
        if not isinstance(self.mutants, Mapping) or not self.mutants:
            raise WeakContractError("MUTANTS must contain at least one planted defect")
        _strings(tuple(self.mutants), "mutant names")
        if not all(map(callable, (self.requires, self.ensures, self.generate_case, *self.mutants.values()))):
            raise ValueError("expected callable predicates, generator and mutants")
        object.__setattr__(self, "mutants", MappingProxyType(dict(self.mutants)))
        literals = _strings(self.forbidden_literals, "forbidden_literals", nonempty=False)
        object.__setattr__(self, "forbidden_literals", literals)
        object.__setattr__(self, "edge_cases", tuple(self.edge_cases))
        object.__setattr__(self, "contract_files", tuple(map(Path, self.contract_files)))
        if type(self.unpack_args) is not bool:
            raise ValueError("UNPACK_ARGS must be a boolean")
        object.__setattr__(self, "examples", MappingProxyType(dict(self.examples)))

    @classmethod
    def from_module(cls, module: Any) -> ContractSpec:
        source = _source(module)
        unpack = hasattr(module, "ENTRY") or hasattr(module, "EXAMPLES")
        return cls(
            getattr(module, "CONTRACT_ID", source.stem if source else None),
            module.requires, module.ensures, module.generate_case,
            getattr(module, "MUTANTS", {}), getattr(module, "FIXTURE_FORBIDDEN_LITERALS", ()),
            getattr(module, "EDGE_CASES", ()), source, getattr(module, "CONTRACT_FILES", ()),
            unpack_args=getattr(module, "UNPACK_ARGS", unpack),
            examples=getattr(module, "EXAMPLES", {}), seed=getattr(module, "SEED", 0),
            cases=getattr(module, "CASES", 250),
            min_valid_witnesses=getattr(module, "MIN_WITNESSES", 50),
        )


def _source(contract: Any) -> Path | None:
    if isinstance(contract, (str, Path)):
        return Path(contract)
    path = contract.source_path if isinstance(contract, ContractSpec) else getattr(contract, "__file__", None)
    return Path(path) if path else None


def _local_helpers(source: Path) -> set[Path]:
    """Follow ordinary sibling imports, including transitive ones, before execution."""
    root = source.parent
    pending = [source]
    seen = set()
    packages = set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                if top in sys.stdlib_module_names:
                    continue
                sibling = root / f"{top}.py"
                if sibling.is_file():
                    pending.append(sibling)
                # Bind the whole local package so relative imports are covered too.
                if top not in packages and (root / top).is_dir():
                    packages.add(top)
                    pending.extend((root / top).rglob("*.py"))
    return seen - {source}


def _load(path: Path) -> Any:
    # Run fresh source without letting sibling files take priority over the
    # standard library, even when the contract lives in the current directory.
    root = path.resolve().parent
    original = sys.path[:]
    existing = set(sys.modules)
    helpers = set()
    sys.path[:] = [p for p in original if Path(p).resolve() != root]
    sys.path.append(str(root))
    try:
        module = SimpleNamespace(**runpy.run_path(str(path)))
    finally:
        sys.path[:] = original
        # A later contract may have its own helper with the same module name.
        for name in set(sys.modules) - existing:
            file = getattr(sys.modules[name], "__file__", None)
            if file and Path(file).absolute().is_relative_to(root):
                # Include imports made dynamically at module scope as well.
                helpers.add(Path(file).absolute().relative_to(root))
                del sys.modules[name]
    module.CONTRACT_FILES = (*getattr(module, "CONTRACT_FILES", ()), *sorted(helpers))
    return module


def _functions(spec: ContractSpec) -> tuple[Callable, ...]:
    return (spec.requires, spec.ensures, spec.generate_case, *(spec.mutants[k] for k in sorted(spec.mutants)))


def _spec(contract: Any) -> ContractSpec:
    if isinstance(contract, (str, Path)):
        return ContractSpec.from_module(_load(Path(contract)))
    supplied = contract if isinstance(contract, ContractSpec) else ContractSpec.from_module(contract)
    if supplied.source_path is None:
        return supplied
    # Module objects can be stale or patched even with an unchanged file.
    # Compare their functions locally and always execute the fresh source.
    fresh = _spec(Path(supplied.source_path))
    if _identity(supplied) != _identity(fresh) or any(
        getattr(a, "__code__", None) != getattr(b, "__code__", None)
        for a, b in zip(_functions(supplied), _functions(fresh))
    ):
        raise ContractTamperError("loaded contract does not match its source")
    return fresh


def _identity(spec: ContractSpec) -> str:
    # Source files carry the portable identity. Fileless specs bind local code
    # and JSON defaults and captures. Declare other external state as inputs.
    code = []
    if spec.source_path is None:
        for fn in _functions(spec):
            body = getattr(fn, "__code__", None)
            if body is None:
                if not getattr(fn, "__module__", None) or not getattr(fn, "__qualname__", None):
                    raise ValueError("fileless contracts require identifiable functions")
                code.append([fn.__module__, fn.__qualname__])
                continue
            captures = [cell.cell_contents for cell in fn.__closure__ or ()]
            code.append([hashlib.sha256(marshal.dumps(body, 2)).hexdigest(),
                         fn.__defaults__, fn.__kwdefaults__, captures])
    identity = [spec.contract_id, sorted(spec.mutants), spec.forbidden_literals, spec.edge_cases, code]
    if spec.unpack_args or spec.examples:
        identity.extend([spec.unpack_args, dict(spec.examples)])
    return _digest(identity)


@dataclass(frozen=True)
class SealManifest:
    schema: str
    contract_id: str
    entrypoint: str | None
    file_hashes: dict[str, str]
    spec_sha256: str
    num_trials: int
    seed: int
    min_valid_witnesses: int
    valid_witnesses: int
    mutant_kills: dict[str, int]
    seal_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _relative(path: Path | None, lock: Path) -> str | None:
    return os.path.relpath(path, lock.parent) if path is not None else None


def _files(paths: Sequence[Path]) -> dict[str, str]:
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def _check_files(expected: Mapping[str, str], directory: Path = Path(".")) -> None:
    for name, digest in expected.items():
        path = directory / name
        try:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ContractTamperError(f"unreadable input: {path}") from exc
        if actual != digest:
            raise ContractTamperError(f"changed input: {path}")


def _write_json(path: Path, text: str) -> None:
    with atomic_writer(path) as stream:
        stream.write(text + "\n")


def _valid(spec: ContractSpec, case: Any) -> bool:
    _json(case)
    valid = spec.requires(deepcopy(case))
    if type(valid) is not bool:
        raise ValueError("requires must return bool")
    return valid


@dataclass(frozen=True)
class _Trial:
    clause: str | None
    output: Any = None
    rejected: bool = False  # Only an explicit false verdict can kill a mutant.


def _judge(spec: ContractSpec, case: Any, output: Any) -> _Trial:
    try:
        verdict = spec.ensures(deepcopy(case), deepcopy(output))
    except KeyboardInterrupt:
        raise
    except BaseException as exc:
        return _Trial(f"ensures raised {type(exc).__name__}: {exc}", output)
    clause = "ensures"
    if isinstance(verdict, tuple) and len(verdict) == 2:
        verdict, clause = verdict
    if type(verdict) is not bool or not isinstance(clause, str):
        raise ValueError("ensures must return bool or (bool, str)")
    return _Trial(None if verdict else clause or "ensures", output, rejected=not verdict)


def _trial(spec: ContractSpec, target: Callable, case: Any) -> _Trial:
    try:
        arg = deepcopy(case)
        if spec.unpack_args and not isinstance(target, SubprocessTarget):
            result = target(*arg)
        else:
            result = target(arg)
        # Round-trip even in-process results. A subclass can override equality
        # and deepcopy, but its methods must never reach the postcondition.
        output = json.loads(_json(result))
    except KeyboardInterrupt:
        raise
    except BaseException as exc:
        return _Trial(f"target raised {type(exc).__name__}: {exc}")
    return _judge(spec, case, output)


class _CaseRandom(random.Random):
    """Keep Random's stream and provide the templates' per-case mulberry32 draws."""

    def below(self, n: int) -> int:
        _integer(n, "n", 1)
        mask = 0xFFFFFFFF
        self.state32 = (self.state32 + 0x6D2B79F5) & mask
        t = self.state32
        t = ((t ^ (t >> 15)) * (t | 1)) & mask
        t ^= (t + ((t ^ (t >> 7)) * (t | 61))) & mask
        return ((t ^ (t >> 14)) & mask) % n


def _generated(spec: ContractSpec, num_trials: int, seed: int):
    rng = _CaseRandom(seed)
    for index in range(num_trials):
        rng.state32 = (seed + index * 0x9E3779B9) & 0xFFFFFFFF
        yield spec.generate_case(rng, index)


def _calibrate(
    spec: ContractSpec, num_trials: int, seed: int, min_valid_witnesses: int,
) -> tuple[int, dict[str, int]]:
    for name, (case, expected) in spec.examples.items():
        if not _valid(spec, case) or _judge(spec, case, json.loads(_json(expected))).clause:
            raise WeakContractError(f"contract rejects example: {name}")
    witnesses = []
    for index, case in enumerate(_generated(spec, num_trials, seed)):
        if _valid(spec, case):
            witnesses.append((index, deepcopy(case)))
    if len(witnesses) < min_valid_witnesses:
        raise ContractVacuityError(f"{len(witnesses)} valid witnesses, need {min_valid_witnesses}")

    kills = {}
    for name, mutant in sorted(spec.mutants.items()):
        for index, case in witnesses:
            if _trial(spec, mutant, case).rejected:
                kills[name] = index
                break
    survivors = sorted(spec.mutants.keys() - kills.keys())
    if survivors:
        raise WeakContractError(f"surviving mutants: {survivors}")
    return len(witnesses), kills


def seal_contract(
    contract_module_or_path: Any,
    lock_path: str | Path = _DEFAULT_LOCK,
    *,
    contract_paths: Sequence[Path] = (),
    num_trials: int | None = None,
    seed: int | None = None,
    min_valid_witnesses: int | None = None,
) -> SealManifest:
    """Record the first generated index exposing each defect. Publish only on success."""
    spec = _spec(contract_module_or_path)
    num_trials = spec.cases if num_trials is None else num_trials
    seed = spec.seed if seed is None else seed
    min_valid_witnesses = spec.min_valid_witnesses if min_valid_witnesses is None else min_valid_witnesses
    _integer(num_trials, "num_trials", 1)
    _integer(seed, "seed")
    _integer(min_valid_witnesses, "min_valid_witnesses", 1)
    lock = Path(lock_path)
    source = _source(spec)
    base = source.parent if source else Path(".")
    paths = [*map(Path, contract_paths), *(base / p for p in spec.contract_files)]
    if source:
        paths.append(source)
        paths.extend(sorted(_local_helpers(source)))
    if any(p.resolve() == lock.resolve() for p in paths):
        raise ValueError("the lock cannot overwrite a contract input")
    files = {os.path.relpath(p, lock.parent): digest for p, digest in _files(paths).items()}
    valid, kills = _calibrate(spec, num_trials, seed, min_valid_witnesses)
    body = dict(
        schema=_SCHEMA, contract_id=spec.contract_id, entrypoint=_relative(source, lock),
        file_hashes=files, spec_sha256=_identity(spec), num_trials=num_trials, seed=seed,
        min_valid_witnesses=min_valid_witnesses, valid_witnesses=valid, mutant_kills=kills,
    )
    manifest = SealManifest(**body, seal_sha256=_digest(body))
    lock.parent.mkdir(parents=True, exist_ok=True)
    _check_files(files, lock.parent)
    _write_json(lock, _json(manifest.to_dict()))
    return manifest


def _check_lock(lock: Path, contract: Any, pin: str | None) -> tuple[SealManifest, ContractSpec]:
    try:
        body = json.loads(lock.read_text(encoding="utf-8"))
        digest = body.pop("seal_sha256")
        if digest != _digest(body) or body["schema"] != _SCHEMA:
            raise ValueError("lock hash or schema mismatch")
        manifest = SealManifest(**body, seal_sha256=digest)
        if pin is not None and manifest.seal_sha256 != pin:
            raise ValueError("seal does not match the pinned SHA-256")
        _integer(manifest.seed, "seed")
        _integer(manifest.min_valid_witnesses, "min_valid_witnesses", 1)
        _integer(manifest.valid_witnesses, "valid_witnesses", manifest.min_valid_witnesses)
        _integer(manifest.num_trials, "num_trials", manifest.valid_witnesses)
        for index in manifest.mutant_kills.values():
            _integer(index, "mutant witness index", 0)
            if index >= manifest.num_trials:
                raise ValueError("mutant witness outside generated stream")
        entry = _relative(_source(contract), lock)
        if entry != manifest.entrypoint or (entry and entry not in manifest.file_hashes):
            raise ValueError("contract entrypoint mismatch")
        _check_files(manifest.file_hashes, lock.parent)
        # Do not run contract code until every sealed input has been checked.
        if entry:
            for helper in _local_helpers(lock.parent / entry):
                if _relative(helper, lock) not in manifest.file_hashes:
                    raise ValueError(f"unsealed local helper: {helper}")
        spec = _spec(contract)
        base = spec.source_path.parent if spec.source_path else Path(".")
        for path in spec.contract_files:
            if _relative(base / path, lock) not in manifest.file_hashes:
                raise ValueError(f"unsealed contract input: {path}")
        if (_identity(spec) != manifest.spec_sha256 or spec.contract_id != manifest.contract_id
                or set(spec.mutants) != set(manifest.mutant_kills)):
            raise ValueError("contract identity mismatch")
        # Even unchanged source can depend on mutable external state.
        replay = _calibrate(spec, manifest.num_trials, manifest.seed, manifest.min_valid_witnesses)
        if replay != (manifest.valid_witnesses, manifest.mutant_kills):
            raise ValueError("contract calibration changed")
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        raise ContractTamperError(f"invalid contract lock: {exc}") from exc
    return manifest, spec


@dataclass(frozen=True)
class EscapeHatchFinding:
    path: str
    line: int
    kind: str
    detail: str


_SUPPRESS = re.compile(r"\btype\s*:\s*ignore\b|@ts-(?:ignore|expect-error)\b|\beslint-disable\b", re.I)
_SKIP = {"skip", "skipif", "skipIf", "skipUnless", "xfail", "expectedFailure"}
_FOREIGN = re.compile(
    r"(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)"
    r"|(?P<string>\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)"
    r"|(?P<number>(?<!\w)-?\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"|(?P<skip>\.\s*(?:skip|xfail)\s*\(|#\s*\[\s*ignore\b)"
    r"|(?P<exit>\bprocess\s*\.\s*exit\b)"
)


def _silent(handler: ast.ExceptHandler) -> bool:
    # An empty body is silent for any handler. Treat a return-only fallback
    # as suspect for broad catches, leaving specific error recovery alone.
    broad = handler.type is None or any(
        isinstance(node, (ast.Name, ast.Attribute)) and _name(node) in ("Exception", "BaseException")
        for node in ast.walk(handler.type)
    )
    return all(
        isinstance(stmt, ast.Pass) or (broad and isinstance(stmt, ast.Return))
        or (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
            and stmt.value.value is Ellipsis)
        for stmt in handler.body
    )


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    return node.attr if isinstance(node, ast.Attribute) else ""


def _scan_python(source: str, report: Callable, check_literal: Callable) -> None:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        report(exc.lineno or 1, "syntax_error", exc.msg)
        return
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.NUMBER:
            check_literal(token.start[0], token.string)
        if token.type == tokenize.COMMENT and (match := _SUPPRESS.search(token.string)):
            report(token.start[0], "suppression", match.group())
    skip_names = _SKIP | {
        alias.asname for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
        for alias in node.names if alias.name in _SKIP and alias.asname
    }
    for node in ast.walk(tree):
        if isinstance(node, (ast.Name, ast.Attribute)) and _name(node) == "SystemExit":
            report(node.lineno, "process_exit", "SystemExit")
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            access = f"{node.value.id}.{node.attr}"
            if access in {"sys.exit", "os._exit"}:
                report(node.lineno, "process_exit", access)
            elif access == "sys.modules":
                report(node.lineno, "module_tamper", access)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                access = f"{node.module}.{alias.name}"
                if access in {"sys.exit", "os._exit", "builtins.SystemExit"}:
                    report(node.lineno, "process_exit", access)
                elif access == "sys.modules":
                    report(node.lineno, "module_tamper", access)
        elif isinstance(node, ast.ExceptHandler) and _silent(node):
            report(node.lineno, "silent_exception", "empty or broad return-only handler")
        elif isinstance(node, ast.Call) and _name(node.func) in skip_names:
            report(node.lineno, "test_skip", _name(node.func))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for decorator in node.decorator_list:
                if _name(decorator) in skip_names:
                    report(decorator.lineno, "test_skip", _name(decorator))
        elif isinstance(node, ast.Constant) and type(node.value) in (int, float, str, bytes):
            check_literal(node.lineno, str(node.value))
        elif (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
              and isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float)):
            check_literal(node.lineno, str(-node.operand.value))


def scan_impl_escape_hatches(
    impl_paths: Sequence[Path], forbidden_literals: Sequence[str] = (),
) -> list[EscapeHatchFinding]:
    """Inspect Python syntax and JS, TS or Rust tokens, ignoring ordinary comments."""
    literals = _strings(forbidden_literals, "forbidden_literals", nonempty=False)
    forbidden = sorted({v for v in literals if len(v) >= 4})
    findings = set()
    for path in map(Path, impl_paths):
        source = path.read_text(encoding="utf-8")

        def report(line: int, kind: str, detail: str) -> None:
            findings.add(EscapeHatchFinding(str(path), line, kind, detail))

        def check_literal(line: int, text: str) -> None:
            for value in forbidden:
                if value in text:
                    report(line, "forbidden_literal", value)

        if path.suffix.lower() == ".py":
            _scan_python(source, report, check_literal)
            continue
        line, offset = 1, 0
        for token in _FOREIGN.finditer(source):
            line += source.count("\n", offset, token.start())
            offset = token.start()
            text = token.group()
            if token.lastgroup == "comment":
                for match in _SUPPRESS.finditer(text):
                    report(line + text.count("\n", 0, match.start()), "suppression", match.group())
            elif token.lastgroup == "skip":
                report(line, "test_skip", text)
            elif token.lastgroup == "exit":
                report(line, "process_exit", text)
            elif token.lastgroup == "number":
                check_literal(line, text)
                check_literal(line, text.replace("_", ""))
            else:
                check_literal(line, text[1:-1])
    return sorted(findings, key=lambda item: (item.path, item.line, item.kind, item.detail))


def shrink_counterexample(
    case: Any, predicate_fails: Callable[[Any], bool], max_steps: int = 120,
) -> Any:
    """Reduce a known failure with a single budget across all nested fields.

    Test whole cases, even while shrinking a child. A removed key or element
    may make the case structurally invalid, so a lookup error rejects that edit.
    """
    _integer(max_steps, "max_steps", 0)
    remaining = max_steps

    def accept(candidate: Any) -> bool:
        nonlocal remaining
        if not remaining:
            return False
        remaining -= 1
        try:
            return predicate_fails(deepcopy(candidate)) is True
        except (LookupError, TypeError, AttributeError):
            return False

    def shrink(value: Any, test: Callable[[Any], bool]) -> Any:
        if not remaining:
            return value
        if type(value) in (int, float):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("expected a finite number")
            zero = type(value)(0)
            if not value:
                return value
            if test(zero):
                return zero
            sign = -1 if value < 0 else 1
            low, high = zero, abs(value)
            if type(value) is float and not value.is_integer():
                rounded = float(int(high))
                if rounded and test(sign * rounded):
                    high = rounded
                else:
                    low = rounded
                    while remaining:
                        mid = low + (high - low) / 2
                        if not low < mid < high:
                            break
                        if test(sign * mid):
                            high = mid
                        else:
                            low = mid
                    return sign * high
            while remaining and high - low > 1:
                mid = low + (high - low) // 2
                if not low < mid < high:
                    break
                if test(sign * mid):
                    high = mid
                else:
                    low = mid
            return sign * high

        if type(value) not in (str, tuple, list, dict):
            return value
        # Remove contiguous chunks, eventually testing single keys or items.
        width = len(value)
        while remaining and width:
            start = 0
            while remaining and start < len(value):
                if isinstance(value, dict):
                    removed = set(list(value)[start:start + width])
                    candidate = {k: v for k, v in value.items() if k not in removed}
                else:
                    candidate = value[:start] + value[start + width:]
                if test(candidate):
                    value = candidate
                else:
                    start += width
            width = (width + 1) // 2 if width > 1 else 0
        if isinstance(value, str):
            return value

        for key in tuple(value) if isinstance(value, dict) else range(len(value)):
            if not remaining:
                break

            def replace(child: Any) -> Any:
                if isinstance(value, dict):
                    return {**value, key: child}
                return value[:key] + type(value)([child]) + value[key + 1:]

            value = replace(shrink(value[key], lambda child: test(replace(child))))
        return value

    return shrink(deepcopy(case), accept)


@dataclass(frozen=True)
class VerificationBOM:
    contract_id: str
    seal_sha256: str
    lock_sha256: str
    impl_hashes: dict[str, str]
    num_trials: int
    seed: int
    passed: bool
    valid_witnesses: int
    mutants_verified: int
    escape_hatches: tuple[EscapeHatchFinding, ...]
    minimal_counterexample: Any
    violated_clause: str | None
    observed_output: Any
    vbom_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _cases(spec: ContractSpec, num_trials: int, seed: int):
    # Only generated cases from the requested seed count toward coverage.
    for case in spec.edge_cases:
        yield False, case
    for case in _generated(spec, num_trials, seed):
        yield True, case
    for edge in (0, 1, 2**32 - 1):
        if seed != edge:
            yield False, next(_generated(spec, 1, edge))


def verify_contract(
    lock_path: str | Path,
    contract_module_or_path: Any,
    target_fn_or_cmd: Callable | Sequence[str] | str,
    impl_paths: Sequence[Path],
    num_trials: int | None = 500,
    seed: int | None = 0,
    *,
    pin: str | None = None,
) -> VerificationBOM:
    """Scan before loading a FILE:FUNCTION or starting a JSON target.

    For callables and compiled targets the caller supplies the source paths.
    Pass None for the trial count or seed to replay the corresponding sealed setting.
    """
    manifest, spec = _check_lock(Path(lock_path), contract_module_or_path, pin)
    num_trials = manifest.num_trials if num_trials is None else num_trials
    seed = manifest.seed if seed is None else seed
    _integer(num_trials, "num_trials", 1)
    _integer(seed, "seed")
    paths = list(map(Path, impl_paths))
    if not paths:
        raise ValueError("impl_paths must include implementation source")
    target = target_fn_or_cmd
    if isinstance(target, str):
        file, sep, name = target.rpartition(":")
        if not sep or not name.isidentifier():
            raise ValueError("expected FILE:FUNCTION")
        paths.append(Path(file))
        target = SubprocessTarget([
            sys.executable, "-I", "-B", "-c", _PYTHON_TARGET, file,
            name, "1" if spec.unpack_args else "0",
        ])
    elif not callable(target):
        target = SubprocessTarget(target)
    if isinstance(target, SubprocessTarget):
        for argument in target.cmd:
            path = Path(argument)
            if path.suffix in {".py", ".mjs", ".js", ".ts", ".rs"} and path.is_file():
                paths.append(path)
    paths = list(dict.fromkeys(paths))
    hashes = _files(paths)
    findings = tuple(scan_impl_escape_hatches(paths, spec.forbidden_literals))
    valid = 0

    def report(clause: str | None = None, case: Any = None, output: Any = None) -> VerificationBOM:
        body = dict(
            contract_id=spec.contract_id, seal_sha256=manifest.seal_sha256,
            lock_sha256=manifest.seal_sha256, impl_hashes=hashes,
            num_trials=num_trials, seed=seed, passed=clause is None, valid_witnesses=valid,
            mutants_verified=len(manifest.mutant_kills), escape_hatches=findings,
            minimal_counterexample=case, violated_clause=clause, observed_output=output,
        )
        digest = _digest({**body, "escape_hatches": [asdict(item) for item in findings]})
        return VerificationBOM(**body, vbom_sha256=digest)

    if findings:
        return report("escape_hatches")
    for name, (case, expected) in spec.examples.items():
        trial = _trial(spec, target, case)
        if trial.clause or _json(trial.output) != _json(expected):
            return report(trial.clause or f"example: {name}", case, trial.output)

    for requested, case in _cases(spec, num_trials, seed):
        if not _valid(spec, case):
            continue
        if requested:
            valid += 1
        trial = _trial(spec, target, case)
        if trial.clause is None:
            continue

        def still_fails(candidate: Any) -> bool:
            nonlocal trial
            try:
                valid_candidate = _valid(spec, candidate)
            except (ValueError, ArithmeticError):
                return False
            if not valid_candidate:
                return False
            observed = _trial(spec, target, candidate)
            if observed.clause is None:
                return False
            trial = observed
            return True

        minimal = shrink_counterexample(case, still_fails)
        return report(trial.clause, minimal, trial.output)
    needed = min(manifest.min_valid_witnesses, max(1, num_trials // 4))
    if valid < needed:
        message = f"seed {seed} generated {valid} valid witnesses, need {needed}"
        raise ContractVacuityError(message, report(message))
    _check_files(manifest.file_hashes, Path(lock_path).parent)
    _check_files(hashes)
    return report()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    seal = commands.add_parser("seal", help="test and seal a contract")
    verify = commands.add_parser("verify", help="verify an implementation against the lock")
    for command in (seal, verify):
        command.add_argument("contract", type=Path)
        command.add_argument("--lock", "--lock-path", type=Path, default=Path(_DEFAULT_LOCK))
        command.add_argument("--trials", "--num-trials", "--cases", type=int)
        command.add_argument("--seed", type=int)
    seal.add_argument("--min-valid-witnesses", type=int)
    seal.add_argument("--contract-file", type=Path, action="append", default=[])
    verify.add_argument("--impl", type=Path, action="extend", nargs="+", required=True)
    verify.add_argument("--pin", metavar="SEAL_SHA256", help="require the reviewer's seal digest")
    verify.add_argument("--out", type=Path, metavar="VBOM_PATH", help="also write the JSON report here")
    verify.add_argument("--argv", action="store_true", help="send JSON as a final argument instead of stdin")
    targets = verify.add_mutually_exclusive_group(required=True)
    targets.add_argument("--target", metavar="FILE:FUNCTION")
    targets.add_argument("--cmd", nargs=argparse.REMAINDER, help="JSON target command, must be last")
    args = parser.parse_args(argv)
    try:
        if args.command == "seal":
            manifest = seal_contract(
                args.contract, args.lock, contract_paths=args.contract_file, num_trials=args.trials,
                seed=args.seed, min_valid_witnesses=args.min_valid_witnesses,
            )
            print(_json({**manifest.to_dict(), "lock_sha256": manifest.seal_sha256}))
            return 0
        target = args.target or SubprocessTarget(args.cmd, use_argv=args.argv)
        try:
            bom = verify_contract(args.lock, args.contract, target, args.impl, args.trials,
                                  args.seed, pin=args.pin)
            status = 0 if bom.passed else 1
        except ContractVacuityError as exc:
            if exc.bom is None:
                raise
            bom, status = exc.bom, 2
        text = _json(bom.to_dict())
        if args.out:
            sealed = json.loads(args.lock.read_text(encoding="utf-8"))["file_hashes"]
            inputs = [args.lock, *(args.lock.parent / name for name in sealed), *map(Path, bom.impl_hashes)]
            if args.out.resolve() in {path.resolve() for path in inputs}:
                raise ValueError("the report cannot overwrite a verification input")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            _write_json(args.out, text)
        print(text)
        return status
    except (OSError, SyntaxError, AttributeError, TypeError, ValueError) as exc:
        print(_json({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
