"""One fixed fabricated input. No connection settings, notes or external calls."""

import json
import sys
from pathlib import Path

from aclarai_contracts import Evidence, Ref, Scope
from aclarai_reasoning import synthesize

evidence = Evidence(
    Ref(Scope("hindsight", "synthetic-lab"), "sensors", "signal", "1"),
    "The display stayed green because silent beacons were omitted from the count.",
)


def main():
    def infer(prompt):
        if len(sys.argv) == 1:
            print(prompt)
            raise SystemExit
        result = Path(sys.argv[1]).read_text()
        reading = json.loads(result)
        assert set(reading) == {"interpretation", "uncertainty", "evidence", "test"}
        return result

    pages = synthesize((evidence,), model=infer)
    assert {p.kind for p in pages} == {"synthesis", "topic", "subject", "concept"}
    assert all(p.citations == (evidence.ref,) for p in pages)
    print(next(p.body for p in pages if p.kind == "synthesis"))


if __name__ == "__main__":
    main()
