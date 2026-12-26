"""Replay selection and valuation from fold aggregates. Standard library only."""

import csv
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

DATA = Path(__file__).with_name("results")
TOL = 1e-12


def read(name):
    with (DATA / name).open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def values(row, metric):
    scores = [float(row[f"{metric}{i}"]) for i in (1, 2, 3)]
    if any(not isfinite(x) or (metric == "auc" and not 0 <= x <= 1) for x in scores):
        raise ValueError(f"Invalid inner {metric} values")
    return scores


def passes(diffs, threshold):
    return mean(diffs) + TOL >= threshold and sum(d > TOL for d in diffs) >= 2


def select(rows, metric, threshold):
    """Apply the replacement rule to all candidates against the matching V1 choice."""
    role = "rank_base" if metric == "auc" else "cash_base"
    baselines = [r for r in rows if r["role"] == role]
    if len(baselines) != 1:
        raise ValueError(f"Expected one {role} per scope")
    base = baselines[0]
    reference = values(base, metric)
    eligible = []
    for row in rows:
        if row["role"] != "candidate":
            continue
        diffs = [x - y for x, y in zip(values(row, metric), reference)]
        if passes(diffs, threshold):
            eligible.append(row)
    if not eligible:
        return base, 0
    pool = eligible
    for objective in (lambda v: -mean(v), stdev):
        best = min(objective(values(r, metric)) for r in pool)
        pool = [r for r in pool if objective(values(r, metric)) <= best + TOL]
    winner = min(pool, key=lambda r: (int(r["models"]), int(r["iterations"]),
                                      int(r["calibrators"]), r["id"]))
    return winner, len(eligible)


def policy_check(grid, winner):
    """Reprice the selected targeting model's 32 rules from three inner folds."""
    expected = {str(bp) for bp in range(0, 1501, 50)} | {"margin"}
    if len(grid) != 32 or {r["policy"] for r in grid} != expected:
        raise ValueError("Incomplete policy grid")
    if winner["policy"] not in expected:
        raise ValueError("Unknown selected policy")
    scores = {}
    for row in grid:
        rule = row["policy"]
        cash = []
        for i in "123":
            n, calls, tp = (int(row[k + i]) for k in ("n", "calls", "tp"))
            if n <= 0 or n != int(grid[0]["n" + i]):
                raise ValueError("Invalid or inconsistent inner fold size")
            if not 0 <= tp <= calls <= n * 15 // 100 or (rule != "margin" and calls != n * int(rule) // 10000):
                raise ValueError("Invalid inner contact counts")
            cash.append((80 * tp - 20 * calls) / n * 8000)
        if rule == winner["policy"] and cash != values(winner, "cash"):
            raise ValueError("Selected policy does not match the inner results")
        scores[rule] = mean(cash)
    if scores[winner["policy"]] != max(scores.values()):
        raise ValueError("Selected policy is suboptimal")
    return scores["1500"] - scores["1450"]


def replay_search(rows, grid, selected):
    if sum(r["role"] == "candidate" for r in rows) != 1183:
        raise ValueError("Incomplete search record")
    print("Scope   AUC pass   Profit pass   Contact   15% vs 14.5% ($/8k)   Ranking / targeting")
    policies = {}
    best_gain = (-float("inf"), "")
    for scope in ("1", "2", "3", "4", "5", "all"):
        subset = [r for r in rows if r["scope"] == scope]
        rank, nr = select(subset, "auc", 0.0005)
        cash, nc = select(subset, "cash", 240)
        delta = policy_check([r for r in grid if r["scope"] == scope], cash)
        base = next(r for r in subset if r["role"] == "cash_base")
        reference = values(base, "cash")
        for row in subset:
            if row["role"] == "candidate":
                diffs = [x - y for x, y in zip(values(row, "cash"), reference)]
                gain = mean(diffs)
                if not passes(diffs, 240):
                    best_gain = max(best_gain, (gain, scope))
        policies[scope] = int(cash["policy"])
        print(f"{scope:>5} {nr:10} {nc:13} {policies[scope] / 100:8.1f}%"
              f" {delta:+20.2f}   {rank['recipe']} / {cash['recipe']}")
    for task, winner in (("ranking", rank), ("targeting", cash)):
        if selected[task]["id"] != winner["id"]:
            raise ValueError(f"Final {task} ID does not match selection")
        print(f"Final {task} ID: {winner['id']}")
    print(f"Best rejected profit gain: {best_gain[0]:+.2f} USD per 8,000 (scope {best_gain[1]})")
    return policies


def feature_changes(rows):
    """Hold hyperparameters fixed across raw and enhanced inputs."""
    pairs = {}
    for r in rows:
        if r["scope"] == "all" and r["role"] == "candidate" and r["pair"]:
            pairs.setdefault(r["pair"], {})[r["id"] != r["pair"]] = r
    for pair in pairs.values():
        yield tuple(mean(values(pair[True], k)) - mean(values(pair[False], k))
                    for k in ("auc", "cash"))


def summarize(folds, policies):
    if [r["fold"] for r in folds] != list("12345") or sum(int(r["n"]) for r in folds) != 26246:
        raise ValueError("Expected five outer folds and 26,246 observations")
    auc = {"v1": [], "r2": []}
    profits, marginal = [], []
    print("\nFold     V1 AUC     R2 AUC   Calls    TP    FP   Profit / 8,000")
    for fold in folds:
        r = {k: int(v) for k, v in fold.items()}
        n, p, calls = r["n"], r["positives"], r["calls"]
        bp = policies[fold["fold"]]
        if not 0 < p < n or not 0 <= r["tp"] <= p or not 0 <= r["fp"] <= n - p:
            raise ValueError("Invalid outer class or outcome counts")
        if bp not in (1450, 1500) or bp != r["basis_points"] or calls != n * bp // 10000:
            raise ValueError("Inconsistent policy or contact budget")
        if r["changed_actions"] or calls != r["tp"] + r["fp"] or r["tp"] != r[f"tp{bp}"]:
            raise ValueError("The versions cannot share these outcome counts")
        pair_limit = 2 * p * (n - p)
        for version in auc:
            pairs = r[f"{version}_pairs2"]
            if not 0 <= pairs <= pair_limit:
                raise ValueError("AUC pair count is out of range")
            auc[version].append(pairs / pair_limit)
        profits.append(8000 * (60 * r["tp"] - 20 * r["fp"]) / n)
        extra = n * 1500 // 10000 - n * 1450 // 10000
        for rate in (1450, 1500):
            k = n * rate // 10000
            tp = r[f"tp{rate}"]
            if not 0 <= tp <= min(p, k) or k - tp > n - p:
                raise ValueError("Invalid outcomes at a fixed contact rate")
        added_tp = r["tp1500"] - r["tp1450"]
        if not 0 <= added_tp <= extra:
            raise ValueError("Inconsistent outcomes at nested contact cutoffs")
        marginal.append(8000 * (80 * added_tp - 20 * extra) / n)
        print(f"{r['fold']:4} {auc['v1'][-1]:10.8f} {auc['r2'][-1]:10.8f}"
              f" {calls:7} {r['tp']:5} {r['fp']:5} {profits[-1]:16,.2f}")
    print(f"Mean {mean(auc['v1']):10.8f} {mean(auc['r2']):10.8f} {mean(profits):34,.2f}")
    print(f"Profit SD across folds: {stdev(profits):,.2f} USD")
    print(f"Fixed 15% minus 14.5%: {mean(marginal):+.2f} USD per 8,000")


if __name__ == "__main__":
    inner = read("inner.csv")
    selected = json.loads((DATA / "selected.json").read_text(encoding="utf-8"))
    policies = replay_search(inner, read("policies.csv"), selected)
    changes = list(feature_changes(inner))
    print(f"\n{len(changes)} feature pairs, {sum(x > 0 for x, y in changes)} higher AUC,"
          f" {sum(x > 0 and y > TOL for x, y in changes)} higher on both metrics")
    summarize(read("outer.csv"), policies)
