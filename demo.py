"""A synthetic low-rank rating set: fit it, compare baselines, and recommend for one user."""
import math
import random

from alsmf import predict, rmse, train

rng = random.Random(0)
rank = 3
users = [f"u{i:03d}" for i in range(200)]
items = [f"item{j:02d}" for j in range(60)]
user_vectors = {user: [rng.gauss(0, 1) for _ in range(rank)] for user in users}
item_vectors = {item: [rng.gauss(0, 1) for _ in range(rank)] for item in items}

ratings = []
for user in users:
    for item in rng.sample(items, 12):
        value = sum(a * b for a, b in zip(user_vectors[user], item_vectors[item])) + rng.gauss(0, 0.15)
        ratings.append((user, item, value))
rng.shuffle(ratings)
split = int(len(ratings) * 0.8)
train_rows, test_rows = ratings[:split], ratings[split:]
print(f"{len(ratings)} ratings from {len(users)} users over {len(items)} items, true rank {rank}")
print(f"  {len(train_rows)} training, {len(test_rows)} held out")

model = train(train_rows, factors=3, iterations=15, regularization=0.05, seed=0)
mean_model = {"global_mean": model["global_mean"], "user_index": {}, "item_index": {},
              "user_factors": [], "item_factors": []}
item_totals = {}
item_counts = {}
for user, item, value in train_rows:
    item_totals[item] = item_totals.get(item, 0.0) + value
    item_counts[item] = item_counts.get(item, 0) + 1
item_means = {item: item_totals[item] / item_counts[item] for item in item_totals}
item_rmse = math.sqrt(
    sum((item_means.get(item, model["global_mean"]) - value) ** 2 for _, item, value in test_rows) / len(test_rows)
)
print()
print("held-out RMSE")
print(f"  global mean      {rmse(mean_model, test_rows):.3f}")
print(f"  item mean        {item_rmse:.3f}")
print(f"  ALS rank 3       {rmse(model, test_rows):.3f}")
print(f"  training RMSE    {rmse(model, train_rows):.3f}")

target = "u000"
print()
print("weak regularization is sensitive to the starting point (held-out RMSE, three seeds)")
for seed in (0, 1, 2):
    weak = train(train_rows, factors=3, iterations=15, regularization=0.05, seed=seed)
    strong = train(train_rows, factors=3, iterations=15, regularization=1.0, seed=seed)
    print(f"  seed {seed}: lambda 0.05 {rmse(weak, test_rows):6.3f}   lambda 1.0 {rmse(strong, test_rows):6.3f}")

seen = {item for user, item, _ in train_rows if user == target}
scored = sorted(((predict(model, target, item), item) for item in items if item not in seen), reverse=True)
print()
print(f"top 5 unseen items for {target}, against their true scores")
for score, item in scored[:5]:
    truth = sum(a * b for a, b in zip(user_vectors[target], item_vectors[item]))
    print(f"  {item}  predicted {score:6.2f}  true {truth:6.2f}")
