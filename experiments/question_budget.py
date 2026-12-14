"""Run with python3 -m experiments.question_budget. All cases are synthetic."""

from workshop import QuestionCase, evaluate_question_budget


# Three yes/no questions about a digest. A draft uses the same defaults for
# every request. Two identical drafts can have different correct outcomes.
OPTIONS = ("team", "urgent", "compact")
REQUESTS = {
    "one": (),
    "two": ("team",),
    "three": ("urgent",),
    "four": ("compact",),
    "five": ("urgent", "compact"),
    "six": ("team", "urgent", "compact"),
}


def run():
    cases = [
        QuestionCase(key, {"draft": []}, {q: q in preferred for q in OPTIONS})
        for key, preferred in REQUESTS.items()
    ]

    def ask(visible, available, history):
        return next(q for q in OPTIONS if q in available)

    def revise(visible, revealed):
        digest = set(visible["draft"])
        for name, answer in revealed.items():
            if answer:
                digest.add(name)
            else:
                digest.discard(name)
        return digest

    def correct(case_id, digest):
        return digest == set(REQUESTS[case_id])

    return evaluate_question_budget(cases, revise, ask, grade=correct)


if __name__ == "__main__":
    results = run()
    print("Synthetic digests. Same draft, different preferences. Ask in a fixed order.")
    print("budget   best wins   selector wins   gains   regressions   total asks")
    for row in results["by_budget"]:
        policy = row["selector"]
        print(f"{row['budget']:6} {row['hindsight']['wins']:11} {policy['wins']:15}"
              f" {policy['gains']:7} {policy['regressions']:13} {policy['asks']:12}")
    print("Fewest truthful answers needed per digest", results["minimum_histogram"])
    bound = results["first_choice_bound"]
    print(f"At most one question, best policy on identical inputs wins "
          f"{bound['lower_wins']} to {bound['upper_wins']} of {results['cases']} in sample.")
    if bound["upper_wins"] < results["by_budget"][1]["hindsight"]["wins"]:
        print("The same inputs require different first questions to match hindsight.")
        print("Test whether a new visible clue predicts which preference matters on fresh requests.")
