import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.eval_utils import summarize_records


def load_jsonl(path: Path) -> list[dict[str, Any]]:
  if not path.exists():
    return []
  with open(path, "r", encoding="utf-8") as f:
    return [json.loads(line) for line in f if line.strip()]


def aggregate_splits(
    split_records: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
  out: dict[str, dict[str, Any]] = {}
  all_rows: list[dict[str, Any]] = []
  for split_name in config.SPLITS:
    rows = split_records.get(split_name, [])
    out[split_name] = summarize_records(rows)
    all_rows.extend(rows)
  out["ALL"] = summarize_records(all_rows)
  return out


def classify_v3_outcome(row: dict[str, Any]) -> str:
  """Mutually exclusive Phase 6 diagnosis for V3 rows."""
  label = row.get("eval_label", "unknown")
  escalated = bool(row.get("escalated_to_wiki", False))
  in_kg = bool(row.get("answer_in_v3_kg", row.get("answer_in_filtered", False)))
  in_wiki = bool(row.get("answer_in_wiki_chunks", False))
  in_final_ctx = in_wiki if escalated else in_kg

  if label == "correct":
    return "correct_grounded" if in_final_ctx else "correct_parametric"
  if label == "missing":
    if in_final_ctx:
      return "false_abstention_ctx_has_gt"
    if not row.get("entity_matched", False):
      return "justified_abstention_el_miss"
    return "justified_abstention_retrieval_miss"
  # label == "hallucination"
  if in_final_ctx:
    return "hallucination_despite_gt_in_ctx"
  if not row.get("entity_matched", False):
    return "hallucination_el_miss"
  return "hallucination_unanswerable_ctx"


def print_comparison_table(
    summaries: dict[str, dict[str, dict[str, Any]]],
) -> None:
  header = (
      f"{'Variant':18s} | {'Split':5s} | {'N':4s} | {'Acc':6s} | {'Hal':6s} |"
      f" {'Miss':6s} | {'Truth':6s} | {'Esc':6s} | {'Lat(s)':6s}"
  )
  print("\n" + header)
  print("-" * len(header))
  for split in (*config.SPLITS, "ALL"):
    for variant, split_map in summaries.items():
      st = split_map[split]
      if st["n"] == 0:
        continue
      print(
          f"{variant:18s} | {split:5s} | {st['n']:4d} | {st['acc']:6.3f} |"
          f" {st['hal']:6.3f} | {st['miss']:6.3f} | {st['truth']:6.3f} |"
          f" {st['esc_rate']:6.3f} | {st['avg_lat']:6.2f}"
      )
    print("-" * len(header))


def print_deltas(
    summaries: dict[str, dict[str, dict[str, Any]]],
    ref_name: str,
    target_name: str,
) -> None:
  if ref_name not in summaries or target_name not in summaries:
    return
  print(f"\n=== Delta ({target_name} minus {ref_name}) ===")
  for split in (*config.SPLITS, "ALL"):
    a = summaries[ref_name][split]
    b = summaries[target_name][split]
    if a["n"] == 0 or b["n"] == 0:
      continue
    print(
        f"{split:5s} | dAcc: {b['acc'] - a['acc']:+.3f} | "
        f"dHal: {b['hal'] - a['hal']:+.3f} | "
        f"dMiss: {b['miss'] - a['miss']:+.3f} | "
        f"dTruth: {b['truth'] - a['truth']:+.3f}"
    )


def transition_matrix(
    ref_rows: list[dict[str, Any]], target_rows: list[dict[str, Any]]
) -> dict[str, int]:
  counts: collections.Counter[str] = collections.Counter()
  for r, t in zip(ref_rows, target_rows):
    counts[f"{r.get('eval_label')} -> {t.get('eval_label')}"] += 1
  return dict(counts.most_common())


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Phase 5/6: Benchmark comparison and V3 error analysis."
  )
  parser.add_argument("--result_dir", type=Path, default=config.RESULT_DIR)
  parser.add_argument("--v3_prefix", type=str, default="v3-hybrid-cot")
  parser.add_argument(
      "--out_report",
      type=Path,
      default=config.RESULT_DIR / "phase5_6_comparison_report.json",
  )
  parser.add_argument(
      "--out_samples",
      type=Path,
      default=config.RESULT_DIR / "phase6_v3_error_samples.jsonl",
  )
  args = parser.parse_args()

  variants: dict[str, dict[str, list[dict[str, Any]]]] = {
      "V1-Baseline": {
          s: load_jsonl(args.result_dir / f"baseline-{s}-8b.jsonl")
          for s in config.SPLITS
      },
      "V2-Hybrid-ZS": {
          s: load_jsonl(args.result_dir / f"v2-hybrid-zs-{s}.jsonl")
          for s in config.SPLITS
      },
      "V3-Hybrid-CoT": {
          s: load_jsonl(args.result_dir / f"{args.v3_prefix}-{s}.jsonl")
          for s in config.SPLITS
      },
  }

  summaries = {
      name: aggregate_splits(smap)
      for name, smap in variants.items()
      if any(smap.values())
  }
  print_comparison_table(summaries)
  print_deltas(summaries, "V1-Baseline", "V3-Hybrid-CoT")
  print_deltas(summaries, "V2-Hybrid-ZS", "V3-Hybrid-CoT")

  # Transitions & Phase 6 V3 error slicing
  v1_all = [r for s in config.SPLITS for r in variants["V1-Baseline"][s]]
  v2_all = [r for s in config.SPLITS for r in variants["V2-Hybrid-ZS"][s]]
  v3_all = [
      {**r, "split": s}
      for s in config.SPLITS
      for r in variants["V3-Hybrid-CoT"][s]
  ]

  report: dict[str, Any] = {"summaries": summaries}

  if v3_all:
    if len(v1_all) == len(v3_all):
      t_v1_v3 = transition_matrix(v1_all, v3_all)
      report["transitions_v1_to_v3"] = t_v1_v3
      print("\n=== Transitions: V1-Baseline -> V3-Hybrid-CoT ===")
      for k, v in t_v1_v3.items():
        print(f"  {k:32s}: {v}")

    if len(v2_all) == len(v3_all):
      t_v2_v3 = transition_matrix(v2_all, v3_all)
      report["transitions_v2_to_v3"] = t_v2_v3
      print("\n=== Transitions: V2-Hybrid-ZS -> V3-Hybrid-CoT ===")
      for k, v in t_v2_v3.items():
        print(f"  {k:32s}: {v}")

    # Tier 1 vs Tier 2 performance slice
    t1_only = [r for r in v3_all if not r.get("escalated_to_wiki", False)]
    t2_esc = [r for r in v3_all if r.get("escalated_to_wiki", False)]
    tier_slice = {
        "tier1_kg_answered": summarize_records(t1_only),
        "tier2_wiki_escalated": summarize_records(t2_esc),
    }
    report["v3_tier_slice"] = tier_slice
    print("\n=== V3 Performance by Route ===")
    for k, st in tier_slice.items():
      print(
          f"  {k:22s} | N={st['n']:4d} | Acc={st['acc']:.3f} | "
          f"Hal={st['hal']:.3f} | Miss={st['miss']:.3f} | Truth={st['truth']:.3f}"
      )

    # Phase 6 fine-grained outcome taxonomy
    diag_counts: collections.Counter[str] = collections.Counter()
    samples_by_bucket: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    tag_ok = sum(bool(r.get("final_has_final_tag", False)) for r in v3_all)

    for r in v3_all:
      bucket = classify_v3_outcome(r)
      diag_counts[bucket] += 1
      if bucket not in ("correct_grounded", "correct_parametric"):
        if len(samples_by_bucket[bucket]) < 10:
          samples_by_bucket[bucket].append({
              "bucket": bucket,
              "split": r["split"],
              "question": r["question"],
              "ground_truth": r["ground_truth"],
              "detected_entity": r.get("detected_entity"),
              "entity_matched": r.get("entity_matched"),
              "escalated_to_wiki": r.get("escalated_to_wiki"),
              "answer_in_v3_kg": r.get("answer_in_v3_kg"),
              "answer_in_wiki_chunks": r.get("answer_in_wiki_chunks"),
              "final_answer": r.get("final_answer"),
              "eval_label": r.get("eval_label"),
              "eval_source": r.get("eval_source"),
              "final_cot": r.get("final_cot"),
          })

    report["v3_format_compliance"] = round(tag_ok / len(v3_all), 4)
    report["v3_phase6_diagnosis"] = dict(diag_counts.most_common())

    print(
        f"\n=== Phase 6 V3 Diagnosis (Format Tag Compliance:"
        f" {tag_ok}/{len(v3_all)} = {tag_ok / len(v3_all):.3f}) ==="
    )
    for k, v in diag_counts.most_common():
      print(f"  {k:36s}: {v:4d} ({v / len(v3_all):.1%})")

    args.out_samples.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_samples, "w", encoding="utf-8") as f:
      for bucket_rows in samples_by_bucket.values():
        for item in bucket_rows:
          f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"\nSaved Phase 6 error samples -> {args.out_samples}")

  args.out_report.parent.mkdir(parents=True, exist_ok=True)
  with open(args.out_report, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
  print(f"Saved comparison report -> {args.out_report}")


if __name__ == "__main__":
  main()