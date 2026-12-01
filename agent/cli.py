"""Command-line entry: python3 -m agent.cli "your question" """
from __future__ import annotations

import json
import sys

from .pipeline import answer_question


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print('usage: python3 -m agent.cli "question"', file=sys.stderr)
        return 2
    result = answer_question(" ".join(argv[1:]))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] in ("answered", "abstained") else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
