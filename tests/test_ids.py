from urbantransit.utils.ids import random_ids


def test_random_ids_retries_on_small_range():
    # 15 draws among 10 values miss some of them: the retry draws more
    ids = random_ids(10, low=0, high=10, seed=1)
    assert sorted(ids.to_pylist()) == list(range(10))


def test_random_ids_excludes_values():
    ids = random_ids(5, exclude=[0, 1, 2, 3, 4], low=0, high=10, seed=1)
    assert sorted(ids.to_pylist()) == [5, 6, 7, 8, 9]
