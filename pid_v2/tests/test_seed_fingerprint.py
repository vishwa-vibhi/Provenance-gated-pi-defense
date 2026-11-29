"""
test_seed_fingerprint.py -- regression test for the bug fixed in run_v3.py on 2026-10-09
(results/v3/scores/README_INVALID_SEEDS.md, results/v3/ITEM5_SEED_AUDIT.json): run_lobo_fold()/run_r2()
used to build training data with NO seed threaded into cap_groups()/make_aug(), so every "seed" produced
byte-identical training data for the LOBO folds.

Tests against build_ours_v3fair.get_data()/fingerprint() directly (NOT by importing run_v3, which has no
`if __name__ == "__main__":` guard and runs its entire ~30-minute Items-1-5 pipeline at import time --
far too slow and heavy for a unit test). run_v3.py's fix literally calls these same two functions, so
this test exercises the exact logic the fix now relies on.

Fails if two different seeds give the SAME train_fingerprint in by_seed mode for any protocol -- the
precise symptom of the bug this test guards against.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from build_ours_v3fair import get_data, fingerprint

PROTOCOLS = ["LOBO_BIPIA", "LOBO_InjecAgent", "LOBO_AgentDojo", "R2"]


def test_by_seed_mode_gives_different_train_fingerprints_per_seed():
    for key in PROTOCOLS:
        train0, _ = get_data(key, 0)
        train1, _ = get_data(key, 1)
        fp0, fp1 = fingerprint(train0), fingerprint(train1)
        assert fp0 != fp1, (
            f"{key}: seed 0 and seed 1 produced the SAME train_fingerprint ({fp0}) in by_seed mode -- "
            f"this is exactly the bug fixed in run_v3.py on 2026-10-09 (data not actually varying by seed)."
        )


def test_by_seed_mode_test_fingerprint_is_stable_across_seeds():
    # Test construction must NOT depend on the seed (only training augmentation does).
    for key in PROTOCOLS:
        _, test0 = get_data(key, 0)
        _, test1 = get_data(key, 1)
        _, test2 = get_data(key, 2)
        fp0, fp1, fp2 = fingerprint(test0), fingerprint(test1), fingerprint(test2)
        assert fp0 == fp1 == fp2, (
            f"{key}: test_fingerprint changed across seeds ({fp0}, {fp1}, {fp2}) -- "
            f"test construction must be seed-independent."
        )


def test_three_consecutive_seeds_all_pairwise_different_train_fingerprints():
    for key in PROTOCOLS:
        fps = [fingerprint(get_data(key, s)[0]) for s in (0, 1, 2)]
        assert len(set(fps)) == 3, (
            f"{key}: expected 3 distinct train_fingerprints for seeds 0,1,2 in by_seed mode, got {fps}"
        )


if __name__ == "__main__":
    test_by_seed_mode_gives_different_train_fingerprints_per_seed()
    test_by_seed_mode_test_fingerprint_is_stable_across_seeds()
    test_three_consecutive_seeds_all_pairwise_different_train_fingerprints()
    print("All test_seed_fingerprint tests passed.")
