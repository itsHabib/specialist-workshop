# Did the teacher see the future?

A student learns from predictions supplied by teachers across ordered groups.
If a teacher fitted on its recipient or a later group, its targets may leak
information. Reserved groups must stay untouched, and warm-up groups may supply
history but must not receive teacher data. This check validates the declared
history and complete target inventory before a student uses it.

```python
from workshop.teacher_history import compare

split = {
    "start": {"period": 0, "role": "warmup", "items": ["a"]},
    "next": {"period": 1, "role": "student", "items": ["b", "c"]},
    "held": {"period": 2, "role": "reserved", "items": ["d"]},
}
teachers = [{"id": "teacher-1", "fitted": ["start"],
             "provided": {"next": ["c", "b"]}}]
assert compare(split, teachers)["student_items"] == 2
try:
    compare(split, [{"id": "bad", "fitted": ["next"],
                     "provided": {"next": ["b", "c"]}}])
except ValueError as error:
    assert "not earlier" in str(error)
else:
    raise AssertionError("self-trained teacher was accepted")
```

`compare(split, teachers)` takes a mapping of group names to dictionaries with
exactly `period` (integer), `role` (`warmup`, `student`, or `reserved`), and
`items` (a list of item IDs, nonempty except for reserved groups). Names and IDs
are nonempty trimmed strings; item IDs are scoped within each group. A teacher dictionary
has exactly `id`, `fitted` (nonempty list of source group names) and `provided`
(a nonempty mapping of recipient group names to item ID lists). IDs in each list
must be unique. A group is the atomic fitting unit in the declaration.

Each student group must be provided by exactly one teacher, with precisely its
full item inventory. A teacher may serve multiple groups only if every source
period is strictly earlier than every recipient's period. No reserved group may
be fitted or provided, and warm-up groups cannot receive targets. At least one
student and one reserved group are required. Errors raise `ValueError` with a
reason. Success returns distinct teacher, student-group, student-item,
source-group, source-period, reserved-group and total-period counts.

This validates declarations, not model execution. The caller must supply a
complete, truthful inventory and source membership, ensure aliases do not refer
to the same underlying group or item, and verify that actual target values are
paired to the right cases. The checker cannot see omitted training data or
establish that the supplied values came from the declared teachers. It does not
measure student quality.
