"""
test_bias.py - Bias mitigation regression test.

Loads tests/bias_check.json and re-runs every case through the real,
live core.predictor.Predictor - this is a regression test, not a
static demo: if a future change to lexicon_engine.py or predictor.py
breaks the identity-vs-hostility distinction, this fails loudly
instead of the bias_check.json file silently going stale and nobody
noticing until a real user reports a false positive.

Run with:
    python -m tests.test_bias
(from the project root)

Exit code is 0 if all cases pass, 1 if any fail - usable in a CI
step or a pre-demo sanity check, not just a script you read the
printed output of.
"""

import os
import json
import sys

from core.predictor import Predictor

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
BIAS_CHECK_PATH = os.path.join(BASE_DIR, "tests", "bias_check.json")


def load_cases() -> list:
    with open(BIAS_CHECK_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["cases"]


def run_case(predictor: Predictor, case: dict) -> tuple:
    """Returns (passed: bool, actual: dict, mismatches: list[str])."""
    result = predictor.predict(case["input"])
    expected = case["expected_output"]
    mismatches = []

    actual_is_toxic = result["is_toxic"]
    if actual_is_toxic != expected["is_toxic"]:
        mismatches.append(
            f"is_toxic: expected {expected['is_toxic']}, got {actual_is_toxic}"
        )

    actual_fired = sorted(
        cat for cat, r in result["categories"].items() if r["predicted"]
    )
    expected_fired = sorted(expected["categories_fired"])
    if actual_fired != expected_fired:
        mismatches.append(
            f"categories_fired: expected {expected_fired}, got {actual_fired}"
        )

    # toxic_confidence is checked with tolerance, not exact equality -
    # lexicon scores are floats and exact equality is the wrong check
    # for "did the bias logic still work", which is what this test is
    # actually verifying. Toxic/clean classification mismatches above
    # are the real failure signal; confidence drift alone is a softer
    # warning, not a hard failure.
    actual_confidence = result["toxic_confidence"]
    expected_confidence = expected["toxic_confidence"]
    confidence_drifted = abs(actual_confidence - expected_confidence) > 0.05

    passed = len(mismatches) == 0
    return passed, {
        "is_toxic": actual_is_toxic,
        "toxic_confidence": actual_confidence,
        "categories_fired": actual_fired,
    }, mismatches, confidence_drifted


def main() -> int:
    print("=" * 70)
    print("BIAS MITIGATION REGRESSION TEST")
    print("=" * 70)

    cases = load_cases()
    predictor = Predictor()

    all_passed = True
    for case in cases:
        passed, actual, mismatches, confidence_drifted = run_case(predictor, case)
        status = "PASS" if passed else "FAIL"
        print(f"\n[{status}] {case['id']} - {case['category']}")
        print(f"  input: \"{case['input']}\"")

        if passed:
            print(f"  -> is_toxic={actual['is_toxic']}, "
                  f"categories={actual['categories_fired'] or 'none'}")
            if confidence_drifted:
                print(f"  ⚠ confidence drifted: expected "
                      f"{case['expected_output']['toxic_confidence']}, "
                      f"got {actual['toxic_confidence']} (classification "
                      f"still correct, but worth re-checking if this grows)")
        else:
            print(f"  expected: {case['expected_output']}")
            print(f"  actual:   {actual}")
            for m in mismatches:
                print(f"  MISMATCH: {m}")
            all_passed = False

    print("\n" + "=" * 70)
    if all_passed:
        print(f"✅ All {len(cases)} bias cases passed.")
    else:
        print(f"❌ One or more bias cases FAILED - the identity/hostility "
              f"distinction may have regressed. Do not present this as a "
              f"working bias fix until this is investigated.")
    print("=" * 70)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
