"""Start one work stream: the scheduler of emw/run.py with the units of checks/units.py added.

    PYTHONPATH=src python -m checks.run --plan src/plan_checks.json --stream 0
"""
import sys

from emw import run as R

from . import review, units

R.KINDS.update({**units.KINDS, **review.KINDS})

if __name__ == "__main__":
    sys.exit(R.main())
