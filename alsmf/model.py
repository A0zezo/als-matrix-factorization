"""Alternating least squares for explicit ratings.

Fixing the item factors turns each user's problem into a small ridge regression, and fixing the user
factors does the same for items; alternating between the two converges quickly on synthetic data with a
low-rank structure. The model predicts `global mean + user factor . item factor`, so a user or item the
model has never seen falls back to the global mean instead of a random vector.
"""
from __future__ import annotations

import random


def _solve(matrix, vector):
    size = len(matrix)
    work = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(work[row][column]))
        if abs(work[pivot][column]) < 1e-12:
            work[pivot][column] += 1e-12
        work[column], work[pivot] = work[pivot], work[column]
        for row in range(column + 1, size):
            factor = work[row][column] / work[column][column]
            if factor:
                for k in range(column, size + 1):
                    work[row][k] -= factor * work[column][k]
    answer = [0.0] * size
    for row in range(size - 1, -1, -1):
        total = work[row][size] - sum(work[row][k] * answer[k] for k in range(row + 1, size))
        answer[row] = total / work[row][row]
    return answer


def _check(ratings):
    cleaned = []
    for row in ratings:
        if len(row) != 3:
            raise ValueError("each rating is (user, item, value)")
        user, item, value = row
        cleaned.append((user, item, float(value)))
    if not cleaned:
        raise ValueError("no ratings")
    return cleaned


def train(ratings, factors: int = 8, iterations: int = 10, regularization: float = 0.1, seed: int = 0):
    if factors < 1:
        raise ValueError("factors must be at least 1")
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    if regularization < 0:
        raise ValueError("regularization must be non-negative")
    cleaned = _check(ratings)
    users = sorted({user for user, _, _ in cleaned}, key=str)
    items = sorted({item for _, item, _ in cleaned}, key=str)
    user_index = {user: index for index, user in enumerate(users)}
    item_index = {item: index for index, item in enumerate(items)}
    by_user = {index: [] for index in range(len(users))}
    by_item = {index: [] for index in range(len(items))}
    for user, item, value in cleaned:
        by_user[user_index[user]].append((item_index[item], value))
        by_item[item_index[item]].append((user_index[user], value))
    global_mean = sum(value for _, _, value in cleaned) / len(cleaned)
    rng = random.Random(seed)
    user_factors = [[rng.gauss(0, 0.1) for _ in range(factors)] for _ in users]
    item_factors = [[rng.gauss(0, 0.1) for _ in range(factors)] for _ in items]

    def step(rows, fixed, target):
        for index, observations in rows.items():
            if not observations:
                continue
            gram = [[0.0] * factors for _ in range(factors)]
            rhs = [0.0] * factors
            for other, value in observations:
                vector = fixed[other]
                centred = value - global_mean
                for i in range(factors):
                    rhs[i] += vector[i] * centred
                    for j in range(factors):
                        gram[i][j] += vector[i] * vector[j]
            for i in range(factors):
                gram[i][i] += regularization
            target[index] = _solve(gram, rhs)

    for _ in range(iterations):
        step(by_user, item_factors, user_factors)
        step(by_item, user_factors, item_factors)
    return {
        "users": users,
        "items": items,
        "user_index": user_index,
        "item_index": item_index,
        "user_factors": user_factors,
        "item_factors": item_factors,
        "global_mean": global_mean,
        "factors": factors,
        "iterations": iterations,
        "regularization": regularization,
    }


def predict(model, user, item) -> float:
    global_mean = model["global_mean"]
    user_row = model["user_index"].get(user)
    item_row = model["item_index"].get(item)
    if user_row is None or item_row is None:
        return global_mean
    return global_mean + sum(a * b for a, b in zip(model["user_factors"][user_row], model["item_factors"][item_row]))


def rmse(model, ratings) -> float:
    cleaned = _check(ratings)
    total = sum((predict(model, user, item) - value) ** 2 for user, item, value in cleaned)
    return (total / len(cleaned)) ** 0.5
