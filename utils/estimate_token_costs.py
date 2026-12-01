#!/usr/bin/env python3
"""Recompute token-only cost estimates from published usage and frozen price records.

python3 -I -B utils/estimate_token_costs.py --root .

Uses base pricing only. It does not infer per-request context tiers, cache TTL,
time-window overrides, images, search fees, discarded attempts or actual bills.
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

KINDS = ("input", "cache_read", "cache_write", "output", "reasoning")


def read(path):
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rates(record):
    if not record["pricing_json"]:
        return None
    pricing = json.loads(record["pricing_json"])
    return dict(zip(KINDS, map(Decimal, (
        pricing["prompt"], pricing.get("input_cache_read", pricing["prompt"]),
        pricing.get("input_cache_write", pricing["prompt"]), pricing["completion"],
        pricing.get("internal_reasoning", pricing["completion"]),
    ))))


def components(row, price):
    if price is None:
        return None
    return {kind: Decimal(row["tok_" + kind]) * price[kind] for kind in KINDS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    root = parser.parse_args().root
    directory = root / "results"
    # The published score tables define the requested current cost population.
    models = set(re.findall(r"^\| \d+ \| ([^|]+) \|", (root / "README.md").read_text(), re.M))
    models = {model.strip() for model in models}
    if not models:
        raise ValueError("No displayed models found in README")
    records = {row["model"]: row for row in read(directory / "openrouter_prices.csv")}
    official_path = directory / "official_prices.csv"
    official = {row["model"]: row for row in read(official_path)} if official_path.exists() else {}
    records.update(official)
    price = {model: rates(record) for model, record in records.items()}
    runs = read(directory / "runs.csv")
    by_model = defaultdict(list)
    for row in runs:
        if row["model"] not in models:
            continue
        if row["model"] in official and int(row["tok_cache_write"]) != 0:
            raise ValueError("Official cache storage requires token-hours; token writes alone cannot price it")
        for kind in KINDS:
            value = int(row["tok_" + kind])
            if value < 0:
                raise ValueError("Negative token count")
        parts = components(row, price[row["model"]])
        row["openrouter_estimated_token_cost_usd"] = str(sum(parts.values())) if parts else ""
        row["cost_price_source"] = "volcengine_official" if row["model"] in official else "openrouter"
        by_model[row["model"]].append(row)
    labels = {row["key"]: row["cognitive_demand"] for row in read(root / "docs/cognitive_demand.csv")}
    task_sets = json.loads((directory / "task_sets.json").read_text(encoding="utf-8"))
    sets = {name: set(keys) for name, keys in task_sets["sets"].items()}
    for name, keys in task_sets["sets"].items():
        if len(keys) != len(sets[name]) or not sets[name] <= set(labels):
            raise ValueError("Invalid declared task set")
    summary = read(directory / "summary.csv")
    breakdown = []
    for row in summary:
        model = row["model"]
        if model not in models:
            row.setdefault("openrouter_estimated_mean_cost_usd", "")
            row.setdefault("cost_price_source", "")
            row.setdefault("cost_price_source_url", "")
            continue
        selected = [run for run in by_model[model] if run["task"] in sets[row["set"]]]
        if len(selected) != int(row["tasks"]):
            raise ValueError("Coverage mismatch")
        totals = {kind: sum(int(run["tok_" + kind]) for run in selected) for kind in KINDS}
        rate = price[model]
        costs = {kind: Decimal(totals[kind]) * rate[kind] for kind in KINDS} if rate else None
        total = str(sum(costs.values())) if costs else ""
        row["openrouter_estimated_total_cost_usd"] = total
        average = str(sum(costs.values()) / Decimal(len(selected))) if costs else ""
        row["openrouter_estimated_mean_cost_usd"] = average
        row["cost_runs_available"] = len(selected) if rate else 0
        row.pop("openrouter_prompt_usd_per_million", None)
        row.pop("openrouter_completion_usd_per_million", None)
        record = records[model]
        row["openrouter_id"] = record["openrouter_id"]
        row["openrouter_price_match"] = record["match_status"]
        row["openrouter_price_checked_at_utc"] = record["checked_at_utc"]
        row["cost_price_source"] = "volcengine_official" if model in official else "openrouter"
        row["cost_price_source_url"] = record["source_url"]
        item = {"set": row["set"], "model": model, "tasks": len(selected),
                "estimated_total_cost_usd": total,
                "estimated_mean_cost_usd": average,
                **{"tok_" + kind: totals[kind] for kind in KINDS},
                **{"cost_" + kind + "_usd": str(costs[kind]) if costs else "" for kind in KINDS},
                "cost_runs_available": len(selected) if rate else 0,
                "openrouter_id": record["openrouter_id"], "price_match": record["match_status"],
                "price_checked_at_utc": record["checked_at_utc"],
                "price_source": row["cost_price_source"], "price_source_url": record["source_url"],
                "basis": (record["notes"] if model in official else
                          "base token rates; missing cache rates use prompt; reasoning uses internal_reasoning or completion"
                          if rate else "unavailable: no matching OpenRouter price")}
        breakdown.append(item)
    write(directory / "runs.csv", runs)
    write(directory / "summary.csv", summary)
    write(directory / "cost_estimates.csv", breakdown)
    totals = []
    for name in sets:
        group = [row for row in breakdown if row["set"] == name]
        priced = [row for row in group if row["estimated_total_cost_usd"] != ""]
        missing = [row["model"] for row in group if row["estimated_total_cost_usd"] == ""]
        known = sum((Decimal(row["estimated_total_cost_usd"]) for row in priced), Decimal(0))
        run_count = sum(row["tasks"] for row in priced)
        totals.append({"set": name, "models_in_scope": len(group), "models_priced": len(priced),
                       "priced_runs": run_count, "unpriced_runs": sum(row["tasks"] for row in group) - run_count,
                       "known_estimated_total_cost_usd": str(known),
                       "mean_cost_per_priced_run_usd": str(known / run_count) if run_count else "",
                       "missing_models": "; ".join(sorted(missing)),
                       "complete": not missing})
    write(directory / "cost_totals.csv", totals)
    print(f"Estimated {sum(bool(row['estimated_total_cost_usd']) for row in breakdown)}/{len(breakdown)} groups")


if __name__ == "__main__":
    main()
