"""Bundle one synthetic exercise or check paired scores with standard Python."""

import argparse
import hashlib
import io
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[2]
# This is the entire export boundary. Never crawl the checkout or a state directory.
_FILES = (
    "LICENSE",
    "workshop/teacher_history.py",
    "workshop/forecast_distill.py",
    "workshop/teaching_trial.py",
    "workshop/decision_cost.py",
    "experiments/forecast_lab/COSTS.md",
    "experiments/forecast_lab/TEACHERS.md",
)
_LAUNCHER = {
    "__main__.py": "experiments/forecast_lab/portable/trial.py",
    "README.md": "experiments/forecast_lab/portable/README.md",
    "three.json": "experiments/forecast_lab/portable/three.json",
}


def archive():
    """Return deterministic ZIP bytes for this exact set of source files."""
    files = {}
    for name, path in {**{f: f for f in _FILES}, **_LAUNCHER}.items():
        source = ROOT / path
        if source.resolve() != source:
            raise ValueError(f"Expected an ordinary source file at {path}")
        files[name] = source.read_bytes()
    files["workshop/__init__.py"] = b""
    files["SOURCE.txt"] = (
        "Specialist Workshop\nExact content digests in SHA256SUMS\n"
        + "".join(f"{k} from {v}\n" for k, v in _LAUNCHER.items())
        + "".join(f"{k}\n" for k in _FILES)
    ).encode()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, data in sorted(files.items())
    ).encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as out:
        for name, payload in sorted(files.items()):
            member = zipfile.ZipInfo(name)
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            out.writestr(member, payload)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new ZIP path")
    args = parser.parse_args()
    try:
        data = archive()
        with args.out.open("xb") as stream:
            stream.write(data)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(hashlib.sha256(data).hexdigest(), args.out)


if __name__ == "__main__":
    main()
