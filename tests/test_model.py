import random

import pytest

from alsmf import predict, rmse, train


def make_ratings(seed=0, users=120, items=40, rank=2, noise=0.1, per_user=15):
    rng = random.Random(seed)
    user_vectors = {f"u{i}": [rng.gauss(0, 1) for _ in range(rank)] for i in range(users)}
    item_vectors = {f"i{j}": [rng.gauss(0, 1) for _ in range(rank)] for j in range(items)}
    ratings = []
    for user, vector in user_vectors.items():
        for item in rng.sample(list(item_vectors), per_user):
            value = sum(a * b for a, b in zip(vector, item_vectors[item])) + rng.gauss(0, noise)
            ratings.append((user, item, value))
    return ratings


def split(seed=0):
    ratings = make_ratings(seed=seed)
    random.Random(9).shuffle(ratings)        # otherwise the tail is a whole set of users the model never saw
    return ratings[: len(ratings) * 4 // 5], ratings[len(ratings) * 4 // 5:]


def test_recovers_a_low_rank_structure():
    train_rows, test_rows = split()
    model = train(train_rows, factors=2, iterations=15, regularization=0.05, seed=1)
    error = rmse(model, test_rows)
    assert error < 0.3
    mean_only = {"global_mean": model["global_mean"], "user_index": {}, "item_index": {},
                 "user_factors": [], "item_factors": []}
    assert rmse(mean_only, test_rows) > error


def test_strong_regularization_removes_the_bad_initialisations():
    # with weak regularization, seed 0 lands in a degenerate solution on this data; strong
    # regularization pulls every seed into a usable fit, which is what the README describes
    train_rows, test_rows = split()
    for seed in (0, 1, 2):
        model = train(train_rows, factors=2, iterations=15, regularization=1.0, seed=seed)
        assert rmse(model, test_rows) < 0.5


def test_unseen_user_or_item_predicts_the_global_mean():
    ratings = [("a", "x", 1.0), ("a", "y", 3.0), ("b", "x", 2.0), ("b", "y", 2.0)]
    model = train(ratings, factors=1, iterations=3)
    assert predict(model, "nobody", "x") == pytest.approx(model["global_mean"])
    assert predict(model, "a", "nothing") == pytest.approx(model["global_mean"])


def test_more_factors_do_not_explode_on_this_data():
    ratings = make_ratings(seed=1, rank=2)
    small = train(ratings, factors=1, iterations=10, regularization=0.2)
    large = train(ratings, factors=8, iterations=10, regularization=0.2)
    assert rmse(large, ratings) < rmse(small, ratings)


def test_deterministic_with_a_seed():
    ratings = make_ratings(seed=2, users=30, per_user=10)
    first = train(ratings, factors=3, iterations=5, seed=7)
    second = train(ratings, factors=3, iterations=5, seed=7)
    assert first["user_factors"] == second["user_factors"]
    assert first["item_factors"] == second["item_factors"]


def test_validation():
    with pytest.raises(ValueError):
        train([])
    with pytest.raises(ValueError):
        train([("a", "x")])
    with pytest.raises(ValueError):
        train([("a", "x", 1.0)], factors=0)
    with pytest.raises(ValueError):
        train([("a", "x", 1.0)], iterations=0)
    with pytest.raises(ValueError):
        train([("a", "x", 1.0)], regularization=-1)
