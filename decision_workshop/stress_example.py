"""A service interrupts one-second recordings. Can four polls catch the interruption?"""

import json


def _run(identity, start, duration, phase):
    polls = list(range(phase, 1000, 250))
    hits = [t for t in polls if start <= t < start + duration]
    first = hits[0] if hits else None
    plan = "Poll times in ms. " + ", ".join(map(str, polls)) + "."
    if duration == 0:
        message = "A complete event log confirms a quiet second. No alert was expected."
        correct = first is None
    elif first is None:
        message = "The log recorded an interruption between polls. No alert fired."
        correct = False
    else:
        message = f"First alert at {first} ms, {first-start} ms after the interruption began."
        correct = True
    return dict(input=identity, checks=[len(polls) == 4, correct], notes=[plan, message])


def _case(group, start, duration):
    identity = f"Unavailable from {start} ms up to but excluding {start+duration} ms."
    if not duration:
        identity = "Complete log with no interruption."
    return dict(id=f"{group}-{start}", group=group, baseline=_run(identity, start, duration, 0),
                candidate=_run(identity, start, duration, 125))


def example():
    cases = [_case(group, start, duration)
             for group, duration in (("brief", 50), ("medium", 150), ("long", 300))
             for start in range(0, 250, 25)]
    cases.append(_case("quiet", 0, 0))
    unknown = _case("incomplete", 0, 0)
    for key in ("baseline", "candidate"):
        unknown[key]["input"] = "The event log is missing. No alert was recorded."
        unknown[key]["checks"][1] = None
        unknown[key]["notes"][1] = "No independent record to tell whether a poll missed anything."
    cases.append(unknown)
    return dict(goal="Should we move all four service checks 125 ms later? "
                     "An interruption deserves an alert. Compare the polls with a separate event log "
                     "and keep quiet seconds free of false alarms.",
                baseline="First poll at 0 ms", candidate="First poll at 125 ms",
                stages=["Four polls per second", "Alert agrees with the event log"], cases=cases)


if __name__ == "__main__":
    print(json.dumps(example(), indent=2))
