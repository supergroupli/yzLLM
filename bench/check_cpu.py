"""Run the weight-free CPU regressions from a contributor checkout."""
from bench.check_admission import main as check_admission
from bench.check_mix import check_policy
from bench.check_prefix import check_blocks
from bench.check_protected import check as check_protected
from bench.check_shared import check_lifetime


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run the checks with Python assertions enabled")
    check_admission()
    check_blocks()
    check_lifetime()
    check_protected()
    check_policy()
    print("CPU checks passed for admission, prefix eviction, shared pages and mixed scheduling.")
