"""Test how much adding a stronger baseline changes the decision."""
import argparse
import hashlib
import json
from pathlib import Path
from compare import compare


def run(data):
    names = data['baselines']
    rows = data['rows']
    if (not isinstance(names, list) or not names or
            any(not isinstance(n, str) or not n.strip() for n in names) or
            len(names) != len(set(names))):
        raise ValueError('Give each baseline a distinct nonempty name')
    result = compare(rows)
    if result.get('invalid') or len(rows[0]) != len(names)+2:
        raise ValueError('Expected [group, candidate loss, one loss per baseline] in nonnegative integers')
    first = compare([row[:3] for row in rows])
    return dict(result, strongest=names[result['baseline']], first_only=first,
                reversed_by_stronger=first['advance'] and not result['advance'])


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    args = cli.parse_args()
    content = args.input.read_bytes()
    verdict = run(json.loads(content))
    print(json.dumps(dict(verdict, input_sha256=hashlib.sha256(content).hexdigest()),indent=2))
