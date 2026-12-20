"""Seal a local contract before writing an implementation, then replay it.

    python3 -m workshop.contract_lock seal contract.py
    python3 -m workshop.contract_lock verify contract.py --impl impl.py --target impl.py:solve
    python3 -m workshop.contract_lock verify contract.py --impl impl.mjs --cmd node impl.mjs

Keep the lock with the reviewer. Its digest detects drift, but anyone who can
replace both the contract and the lock can reseal. Declare companion inputs
in CONTRACT_FILES (relative to the module) or pass --contract-file. Python
code runs with caller privileges. The scanner is a heuristic, not a sandbox.
"""

from __future__ import annotations

import argparse
import ast
from copy import deepcopy
from dataclasses import asdict, dataclass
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
import tempfile
import tokenize
from types import MappingProxyType, SimpleNamespace
from typing import Any, Callable, Mapping, Sequence


_SCHEMA = "specialist-workshop/contract-lock-v1"
_DEFAULT_LOCK = ".contract-lock.json"


class ContractVacuityError(ValueError):
    """Too few generated cases satisfied the precondition."""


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


@dataclass(frozen=True)
class ContractSpec:
    contract_id: str
    requires: Callable[[Any], bool]
    ensures: Callable[[Any, Any], bool | tuple[bool, str]]
    generate_case: Callable[[random.Random, int], Any]
    mutants: Mapping[str, Callable[[Any], Any]]
    forbidden_literals: Sequence[str] = ()
    edge_cases: Sequence[Any] = ()
    source_path: Path | None = None
    contract_files: Sequence[Path] = ()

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

    @classmethod
    def from_module(cls, module: Any) -> ContractSpec:
        return cls(
            module.CONTRACT_ID, module.requires, module.ensures, module.generate_case,
            getattr(module, "MUTANTS", {}), getattr(module, "FIXTURE_FORBIDDEN_LITERALS", ()),
            getattr(module, "EDGE_CASES", ()), _source(module), getattr(module, "CONTRACT_FILES", ()),
        )


def _source(contract: Any) -> Path | None:
    if isinstance(contract, (str, Path)):
        return Path(contract)
    path = contract.source_path if isinstance(contract, ContractSpec) else getattr(contract, "__file__", None)
    return Path(path) if path else None


def _load(path: Path) -> Any:
    # Execute the current source even after a same-size, same-second edit.
    sys.path.insert(0, str(path.absolute().parent))
    try:
        return SimpleNamespace(**runpy.run_path(str(path)))
    finally:
        sys.path.pop(0)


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
    return _digest([spec.contract_id, sorted(spec.mutants), spec.forbidden_literals, spec.edge_cases, code])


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


def _valid(spec: ContractSpec, case: Any) -> bool:
    _json(case)
    valid = spec.requires(deepcopy(case))
    if type(valid) is not bool:
        raise ValueError("requires must return bool")
    return valid


def _trial(spec: ContractSpec, target: Callable, case: Any) -> tuple[str | None, Any]:
    """Return a failed clause and the actual output, or None on success."""
    try:
        output = deepcopy(target(deepcopy(case)))
        _json(output)
    except Exception as exc:
        return f"target raised {type(exc).__name__}: {exc}", None
    try:
        verdict = spec.ensures(deepcopy(case), deepcopy(output))
    except Exception as exc:
        return f"ensures raised {type(exc).__name__}: {exc}", output
    clause = "ensures"
    if isinstance(verdict, tuple) and len(verdict) == 2:
        verdict, clause = verdict
    if type(verdict) is not bool or not isinstance(clause, str):
        raise ValueError("ensures must return bool or (bool, str)")
    return (None if verdict else clause or "ensures"), output


def _calibrate(
    spec: ContractSpec, num_trials: int, seed: int, min_valid_witnesses: int,
) -> tuple[int, dict[str, int]]:
    rng = random.Random(seed)
    witnesses = []
    for index in range(num_trials):
        case = spec.generate_case(rng, index)
        if _valid(spec, case):
            witnesses.append((index, deepcopy(case)))
    if len(witnesses) < min_valid_witnesses:
        raise ContractVacuityError(f"{len(witnesses)} valid witnesses, need {min_valid_witnesses}")

    kills = {}
    for name, mutant in sorted(spec.mutants.items()):
        for index, case in witnesses:
            if _trial(spec, mutant, case)[0] is not None:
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
    num_trials: int = 250,
    seed: int = 0,
    min_valid_witnesses: int = 50,
) -> SealManifest:
    """Record the first generated index exposing each defect. Publish only on success."""
    _integer(num_trials, "num_trials", 1)
    _integer(seed, "seed")
    _integer(min_valid_witnesses, "min_valid_witnesses", 1)
    lock = Path(lock_path)
    spec = _spec(contract_module_or_path)
    source = _source(spec)
    base = source.parent if source else Path(".")
    paths = [*map(Path, contract_paths), *(base / p for p in spec.contract_files)]
    if source:
        paths.append(source)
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
    with tempfile.NamedTemporaryFile(dir=lock.parent, delete=False, mode="w", encoding="utf-8") as temp:
        temp.write(_json(manifest.to_dict()) + "\n")
    Path(temp.name).replace(lock)
    return manifest


def _check_lock(lock: Path, contract: Any) -> tuple[SealManifest, ContractSpec]:
    try:
        body = json.loads(lock.read_text(encoding="utf-8"))
        digest = body.pop("seal_sha256")
        if digest != _digest(body) or body["schema"] != _SCHEMA:
            raise ValueError("lock hash or schema mismatch")
        manifest = SealManifest(**body, seal_sha256=digest)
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
        spec = _spec(contract)
        if (_identity(spec) != manifest.spec_sha256 or spec.contract_id != manifest.contract_id
                or set(spec.mutants) != set(manifest.mutant_kills)):
            raise ValueError("contract identity mismatch")
        # A function can depend on mutable state outside its bytecode, such
        # as a bound method's receiver. Replay the original sensitivity test
        # before attributing the recorded mutant kills to an in-memory spec.
        if spec.source_path is None:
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
        if isinstance(node, ast.ExceptHandler) and _silent(node):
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
    yield from spec.edge_cases
    rng = random.Random(seed)
    for index in range(num_trials):
        yield spec.generate_case(rng, index)
    for edge in (0, 1, 2**32 - 1):
        if seed != edge:
            yield spec.generate_case(random.Random(edge), 0)


def verify_contract(
    lock_path: str | Path,
    contract_module_or_path: Any,
    target_fn_or_cmd: Callable | Sequence[str] | str,
    impl_paths: Sequence[Path],
    num_trials: int = 500,
    seed: int = 0,
) -> VerificationBOM:
    """Scan before loading a FILE:FUNCTION or starting a JSON target.

    For callables and compiled targets the caller supplies the source paths.
    The mutant count refers to the validated seal's recorded kills.
    """
    _integer(num_trials, "num_trials", 1)
    _integer(seed, "seed")
    manifest, spec = _check_lock(Path(lock_path), contract_module_or_path)
    paths = list(map(Path, impl_paths))
    if not paths:
        raise ValueError("impl_paths must include implementation source")
    target = target_fn_or_cmd
    if isinstance(target, str):
        file, sep, name = target.rpartition(":")
        if not sep or not name.isidentifier():
            raise ValueError("expected FILE:FUNCTION")
        paths.append(Path(file))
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
            contract_id=spec.contract_id, seal_sha256=manifest.seal_sha256, impl_hashes=hashes,
            num_trials=num_trials, seed=seed, passed=clause is None, valid_witnesses=valid,
            mutants_verified=len(manifest.mutant_kills), escape_hatches=findings,
            minimal_counterexample=case, violated_clause=clause, observed_output=output,
        )
        digest = _digest({**body, "escape_hatches": [asdict(item) for item in findings]})
        return VerificationBOM(**body, vbom_sha256=digest)

    if findings:
        return report("escape_hatches")
    if isinstance(target, str):
        target = getattr(_load(Path(file)), name)
        if not callable(target):
            raise ValueError("target must be callable")

    for case in _cases(spec, num_trials, seed):
        if not _valid(spec, case):
            continue
        valid += 1
        clause, output = _trial(spec, target, case)
        if clause is None:
            continue

        def still_fails(candidate: Any) -> bool:
            nonlocal clause, output
            try:
                valid_candidate = _valid(spec, candidate)
            except (ValueError, ArithmeticError):
                return False
            if not valid_candidate:
                return False
            reason, observed = _trial(spec, target, candidate)
            if reason is None:
                return False
            clause, output = reason, observed
            return True

        minimal = shrink_counterexample(case, still_fails)
        return report(clause, minimal, output)
    if not valid:
        raise ContractVacuityError("verification generated no valid witnesses")
    _check_files(manifest.file_hashes, Path(lock_path).parent)
    _check_files(hashes)
    return report()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    seal = commands.add_parser("seal", help="test and seal a contract")
    verify = commands.add_parser("verify", help="verify an implementation against the lock")
    for command, default in ((seal, 250), (verify, 500)):
        command.add_argument("contract", type=Path)
        command.add_argument("--lock", "--lock-path", type=Path, default=Path(_DEFAULT_LOCK))
        command.add_argument("--trials", "--num-trials", type=int, default=default)
        command.add_argument("--seed", type=int, default=0)
    seal.add_argument("--min-valid-witnesses", type=int, default=50)
    seal.add_argument("--contract-file", type=Path, action="append", default=[])
    verify.add_argument("--impl", type=Path, action="extend", nargs="+", required=True)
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
            print(_json(manifest.to_dict()))
            return 0
        target = args.target or SubprocessTarget(args.cmd, use_argv=args.argv)
        bom = verify_contract(args.lock, args.contract, target, args.impl, args.trials, args.seed)
        print(_json(bom.to_dict()))
        return 0 if bom.passed else 1
    except (OSError, SyntaxError, AttributeError, TypeError, ValueError) as exc:
        print(_json({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
