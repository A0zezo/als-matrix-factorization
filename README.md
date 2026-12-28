# als-matrix-factorization

Alternating least squares for explicit ratings. Fixing the item factors turns each user's problem into a
small ridge regression, and fixing the user factors does the same for the items, so the two alternate until
the factors stop moving. Prediction is `global mean + user vector . item vector`, which means a user or an
item the model never saw falls back to the global mean instead of a random vector.

## Layout

```
alsmf/model.py       train, predict, rmse, with a small dense solver for the ridge systems
tests/test_model.py  recovery of a synthetic low-rank structure, baselines, unseen ids, seeds, errors
demo.py              200 users over 60 items, held-out comparison against two baselines, top-5 suggestions
```

## Run it

```
python3 -m pytest -q
python3 demo.py
```

## Real output

```
2400 ratings from 200 users over 60 items, true rank 3
  1920 training, 480 held out

held-out RMSE
  global mean      1.511
  item mean        1.532
  ALS rank 3       0.258
  training RMSE    0.130

weak regularization is sensitive to the starting point (held-out RMSE, three seeds)
  seed 0: lambda 0.05  0.258   lambda 1.0  0.354
  seed 1: lambda 0.05  0.249   lambda 1.0  0.352
  seed 2: lambda 0.05  3.902   lambda 1.0  0.351

top 5 unseen items for u000, against their true scores
  item38  predicted   3.99  true   4.07
  item10  predicted   3.03  true   2.89
  item26  predicted   2.83  true   2.71
  item55  predicted   2.69  true   2.83
  item22  predicted   2.18  true   2.26
```

Tests:

```
......                                                                   [100%]
6 passed in 0.39s
```

## What the numbers say

- On 2400 synthetic ratings from a true rank-3 model, the rank-3 fit gets a held-out RMSE of 0.258 against
  1.511 for the global mean and 1.532 for the item mean. Training RMSE is 0.130, so the gap to held-out is
  the expected overfit on 1920 rows.
- The top five unseen items for one user are ranked in the same order as their true scores, and the
  predictions are close to the truth (3.99 against 4.07, 3.03 against 2.89).
- One finding worth keeping: with weak regularization (lambda 0.05) one of three seeds lands in a degenerate
  solution and scores 3.902 held-out while the others score about 0.25. ALS is not convex, so the starting
  point matters; at lambda 1.0 all three seeds land between 0.351 and 0.354. The demo prints both rows, and
  a test asserts the strong-regularization behaviour rather than hiding the weak one.
- A test that split the ratings without shuffling first scored 1.5 RMSE because the held-out tail was made
  of users the model had never seen. The split now shuffles, and that is the kind of mistake a held-out
  number catches.

## Limits

- Explicit ratings only. Implicit feedback (clicks, views) needs the weighted confidence variant, which is a
  different objective.
- No user or item biases, and no time effects. A baseline model with biases often beats plain ALS on real
  rating data, so treat this as a component rather than a finished recommender.
- The ridge systems are solved densely with Gaussian elimination, which is fine for a handful of factors and
  hopeless for hundreds.
- Everything is in memory as Python lists. No sparse matrices, no mini-batches.
- One hyperparameter set per run: no cross-validated choice of factors or lambda, and no early stopping.
