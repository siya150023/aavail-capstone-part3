"""Run the whole unit-test suite:  python run-tests.py  (used inside Docker too)"""
import sys

import pytest

if __name__ == "__main__":
    sys.exit(pytest.main(["unittests", "-q"] + sys.argv[1:]))
