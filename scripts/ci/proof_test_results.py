"""Report the per-test results of a fast proof selection."""

import html
from pathlib import Path
from typing import TextIO
import xml.etree.ElementTree as ET


TestCase = tuple[str, str]


def read_results(junit: Path) -> dict[TestCase, str]:
    root = ET.parse(junit).getroot()
    if root.tag != "testsuites":
        raise ValueError("expected nextest's testsuites document")
    outcomes = {}
    for case in root.findall("./testsuite/testcase"):
        # Nextest stores its binary-id in classname.
        binary_id, name = case.get("classname"), case.get("name")
        if not binary_id or not name:
            raise ValueError("test case is missing its binary ID or name")
        identity = (binary_id, name)
        if identity in outcomes:
            raise ValueError(f"duplicate result for {binary_id} / {name}")
        if case.find("failure") is not None or case.find("error") is not None:
            outcomes[identity] = "failed"
        elif case.find("skipped") is not None:
            outcomes[identity] = "skipped"
        else:
            outcomes[identity] = "passed"
    return outcomes


def report_results(junit: Path, expected: set[TestCase] | None, summary: TextIO) -> bool:
    """Append result details and return whether every discovered runnable test passed."""
    try:
        outcomes = read_results(junit)
    except (OSError, ET.ParseError, ValueError) as error:
        print(f"Nextest JUnit results are unavailable. {html.escape(str(error))}\n", file=summary)
        for binary_id, name in sorted(expected or ()):
            print(f"- No recorded result for <code>{html.escape(f'{binary_id} / {name}')}</code>", file=summary)
        print(file=summary)
        return False

    completed = {identity for identity, outcome in outcomes.items() if outcome != "skipped"}
    failed = {identity for identity, outcome in outcomes.items() if outcome == "failed"}
    not_run = outcomes.keys() - completed
    unexpected = set()
    if expected is None:
        print("Test discovery is unavailable. This report cannot identify every test that did not run.\n",
              file=summary)
    else:
        not_run |= expected - completed
        unexpected = outcomes.keys() - expected
    print(f"Nextest recorded results for {len(completed)} completed tests.\n", file=summary)
    for label, identities in (("Failed", failed), ("Not run", not_run), ("Unexpected", unexpected)):
        for binary_id, name in sorted(identities):
            print(f"- {label} <code>{html.escape(f'{binary_id} / {name}')}</code>", file=summary)
    if failed or not_run or unexpected:
        print(file=summary)
    return expected is not None and not (failed or not_run or unexpected)
