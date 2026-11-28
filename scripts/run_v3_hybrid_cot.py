import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DPRContextEncoder,
    DPRContextEncoderTokenizer,
    DPRQuestionEncoder,
    DPRQuestionEncoderTokenizer,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent))

from prepare_sft_candidates import format_triple_line
from src import config
from src.data_utils import (
    extract_entity_name,
    load_baseline_records,
    normalize_text,
)
from src.eval_utils import (
    compose_eval_template,
    has_answer_in_passages,
    is_exact_match,
    summarize_records,
)
from src.wiki_fallback import (
    chunk_text,
    fetch_wiki_article,
    is_abstention,
    load_wiki_cache,
    rank_chunks_dpr,
    should_escalate,
)
from synthesize_sft_cot import (
    COT_SYSTEM_PROMPT,
    extract_final_answer,
    format_evidence_user_prompt,
)
from test_dpr import DPRRetriever

IMG_SUFFIX = ("jpg", "png", "svg", "gif")
DEFAULT_ADAPTER_DIR = (
    config.CHECKPOINT_DIR / "llama3-8b-kerag-cot-qlora" / "final_adapter"
)


class PeftHFGenerator:
  """Llama-3-8B generator with optional LoRA adapter and base-model judge toggle."""

  def __init__(
      self,
      model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct",
      adapter_path: Path | None = DEFAULT_ADAPTER_DIR,
      load_in_4bit: bool = False,
  ):
    use_bf16 = (
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    )
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    self.tokenizer = AutoTokenizer.from_pretrained(model_id)
    if self.tokenizer.pad_token is None:
      self.tokenizer.pad_token = self.tokenizer.eos_token

    if load_in_4bit:
      bnb_config = BitsAndBytesConfig(
          load_in_4bit=True,
          bnb_4bit_compute_dtype=compute_dtype,
          bnb_4bit_quant_type="nf4",
      )
      base_model = AutoModelForCausalLM.from_pretrained(
          model_id,
          quantization_config=bnb_config,
          device_map="auto",
      )
    else:
      base_model = AutoModelForCausalLM.from_pretrained(
          model_id,
          dtype=compute_dtype,
          device_map="auto",
      )

    self.has_adapter = adapter_path is not None
    if adapter_path is not None:
      if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_path}")
      self.model = PeftModel.from_pretrained(base_model, str(adapter_path))
    else:
      self.model = base_model

    self.model.eval()
    self.model.generation_config.max_length = None
    self.terminators = [
        self.tokenizer.eos_token_id,
        self.tokenizer.convert_tokens_to_ids("<|eot_id|>"),
    ]

  def _generate(
      self,
      dialog: dict[str, str],
      max_new_tokens: int = 160,
      temperature: float = 0.0,
  ) -> str:
    messages = [
        {"role": "system", "content": dialog["system"]},
        {"role": "user", "content": dialog["user"]},
    ]
    prompt = self.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "eos_token_id": self.terminators,
        "pad_token_id": self.tokenizer.eos_token_id,
    }
    if temperature > 0:
      gen_kwargs["temperature"] = temperature
    else:
      gen_kwargs["temperature"] = None
      gen_kwargs["top_p"] = None

    with torch.no_grad():
      gen_ids = self.model.generate(**inputs, **gen_kwargs)
    new_tokens = gen_ids[0][inputs["input_ids"].shape[-1] :]
    return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

  def generate_cot(
      self, dialog: dict[str, str], max_new_tokens: int = 160
  ) -> str:
    return self._generate(dialog, max_new_tokens=max_new_tokens, temperature=0.0)

  def generate_base_judge(
      self, dialog: dict[str, str], max_new_tokens: int = 16
  ) -> str:
    if self.has_adapter:
      with self.model.disable_adapter():
        return self._generate(
            dialog, max_new_tokens=max_new_tokens, temperature=0.0
        )
    return self._generate(dialog, max_new_tokens=max_new_tokens, temperature=0.0)


def build_dpr_retriever() -> DPRRetriever:
  ctx_tok = DPRContextEncoderTokenizer.from_pretrained(
      "facebook/dpr-ctx_encoder-single-nq-base"
  )
  ctx_mod = (
      DPRContextEncoder.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base")
      .cuda()
      .eval()
  )
  q_tok = DPRQuestionEncoderTokenizer.from_pretrained(
      "facebook/dpr-question_encoder-single-nq-base"
  )
  q_mod = (
      DPRQuestionEncoder.from_pretrained(
          "facebook/dpr-question_encoder-single-nq-base"
      )
      .cuda()
      .eval()
  )
  return DPRRetriever(q_mod, q_tok, ctx_mod, ctx_tok)


def load_one_hop_cache(
    cache_path: Path = config.DBPEDIA_CACHE_PATH,
) -> tuple[dict[str, list[tuple[str, str, str]]], dict[str, list[tuple[str, str, str]]]]:
  """Loads sparql-one-hop triples from data/cache/cache.jsonl (exact + normalized keys)."""
  exact_cache: dict[str, list[tuple[str, str, str]]] = {}
  norm_cache: dict[str, list[tuple[str, str, str]]] = {}
  if not cache_path.exists():
    return exact_cache, norm_cache
  with open(cache_path, "r", encoding="utf-8") as f:
    for line in f:
      line = line.strip()
      if not line:
        continue
      rec = json.loads(line)
      if (
          isinstance(rec, list)
          and len(rec) >= 3
          and rec[0] == "sparql-one-hop"
          and isinstance(rec[2], list)
      ):
        key_raw = str(rec[1])
        triples = [
            (str(t[0]), str(t[1]), str(t[2]))
            for t in rec[2]
            if isinstance(t, (list, tuple)) and len(t) >= 3
        ]
        exact_cache[key_raw] = triples
        norm_key = normalize_text(extract_entity_name(key_raw))
        if norm_key:
          norm_cache[norm_key] = triples
  return exact_cache, norm_cache


def convert_camel_case_to_words(camel_case_str: str) -> str:
  words: list[str] = []
  current_word = ""
  for char in camel_case_str:
    if char.isupper():
      if current_word:
        words.append(current_word)
      current_word = char.lower()
    else:
      current_word += char
  if current_word:
    words.append(current_word)
  return " ".join(words)


def reconstruct_filtered_kg_triples(
    question: str,
    detected_entity: str,
    exact_cache: dict[str, list[tuple[str, str, str]]],
    norm_cache: dict[str, list[tuple[str, str, str]]],
    dpr: DPRRetriever,
    dpr_one_hop: int = 30,
) -> list[str]:
  """Reproduces Baseline Tier-1 DPR triple filtering and formats triples for CoT."""
  raw = exact_cache.get(detected_entity)
  if raw is None:
    raw = norm_cache.get(normalize_text(extract_entity_name(detected_entity)))
  if not raw:
    return []

  cleaned = sorted({
      tuple(t)
      for t in raw
      if len(t) >= 3 and t[2].split(".")[-1].lower() not in IMG_SUFFIX
  })
  if not cleaned:
    return []

  k_sel = min(dpr_one_hop, len(cleaned))
  pred_strings = [convert_camel_case_to_words(item[1]) for item in cleaned]
  clean_entity = detected_entity.replace("_", " ")
  replaced_q = (
      question.lower()
      .replace(clean_entity.lower(), "")
      .replace(clean_entity.split("(")[0].lower(), "")
  )
  with torch.no_grad():
    top_k = dpr.retrieve_top_k(replaced_q, pred_strings, k=k_sel)
  selected = [cleaned[idx] for idx, _score in top_k]
  return [format_triple_line(t) for t in selected]


def grade_answer(
    question: str, ground_truth: str, answer: str, llm: PeftHFGenerator
) -> tuple[str, str]:
  ans_low = (answer or "").strip().lower()
  if is_exact_match(ans_low, ground_truth):
    return "correct", "exact_match"
  if is_abstention(ans_low):
    return "missing", "abstention"
  eval_dialog = compose_eval_template(question, ground_truth.lower(), ans_low)
  judge_out = llm.generate_base_judge(eval_dialog, max_new_tokens=16).lower()
  label = "hallucination" if "no" in judge_out else "correct"
  return label, f"llm_judge:{judge_out}"


def run_split_v3(
    split_name: str,
    llm: PeftHFGenerator,
    dpr: DPRRetriever,
    exact_kg_cache: dict[str, list[tuple[str, str, str]]],
    norm_kg_cache: dict[str, list[tuple[str, str, str]]],
    wiki_cache: dict[str, str],
    out_dir: Path,
    variant_name: str = "v3-hybrid-cot",
    dpr_one_hop: int = 30,
    top_k_chunks: int = 3,
    max_new_tokens: int = 160,
    limit: int | None = None,
    resume: bool = False,
) -> dict[str, Any]:
  base_rows = load_baseline_records(split_name)
  if limit is not None:
    base_rows = base_rows[:limit]

  out_dir.mkdir(parents=True, exist_ok=True)
  out_path = out_dir / f"{variant_name}-{split_name}.jsonl"

  existing: list[dict[str, Any]] = []
  if resume and out_path.exists():
    with open(out_path, "r", encoding="utf-8") as f:
      existing = [json.loads(line) for line in f if line.strip()]
    print(f"Resuming {out_path} from {len(existing)}/{len(base_rows)}")

  mode = "a" if (resume and existing) else "w"
  records = list(existing)

  with open(out_path, mode, encoding="utf-8") as outfile:
    for row in tqdm(base_rows[len(existing) :], desc=f"V3 [{split_name}]"):
      detected_ent = row.get("detected_entity", "")
      baseline_raw_count = int(row.get("num_raw_triples", 0))

      # --- Tier 1: Fine-Tuned CoT over DPR-filtered 1-hop KG triples ---
      t1_start = time.time()
      if baseline_raw_count > 0:
        kg_triples = reconstruct_filtered_kg_triples(
            question=row["question"],
            detected_entity=detected_ent,
            exact_cache=exact_kg_cache,
            norm_cache=norm_kg_cache,
            dpr=dpr,
            dpr_one_hop=dpr_one_hop,
        )
      else:
        kg_triples = []

      kg_in_ctx = has_answer_in_passages(kg_triples, row["ground_truth"])

      if kg_triples:
        kg_user_prompt = format_evidence_user_prompt({
            "context_type": "kg",
            "context_items": kg_triples,
            "question": row["question"],
        })
        tier1_cot = llm.generate_cot(
            {"system": COT_SYSTEM_PROMPT, "user": kg_user_prompt},
            max_new_tokens=max_new_tokens,
        )
        tier1_ans = extract_final_answer(tier1_cot)
        tier1_has_tag = bool(
            re.search(r"Final Answer:\s*(.+)", tier1_cot, flags=re.IGNORECASE)
        )
      else:
        tier1_cot = ""
        tier1_ans = "I don't know"
        tier1_has_tag = True

      tier1_lat = time.time() - t1_start

      # --- Tier 2: Escalate to Wikipedia fallback if KG empty or Tier 1 abstains ---
      escalate = should_escalate(len(kg_triples), tier1_ans)
      if not escalate:
        tier2_lat = 0.0
        final_ans = tier1_ans
        final_cot = tier1_cot
        final_has_tag = tier1_has_tag
        wiki_found = False
        num_wiki_chunks = 0
        top_wiki_scores: list[float] = []
        in_wiki_chunks = False
        wiki_cot = None
        wiki_ans = None
      else:
        t2_start = time.time()
        ent_query = detected_ent or row.get("gt_entity", "")
        article_text = fetch_wiki_article(
            entity_or_uri=ent_query,
            cache=wiki_cache,
            cache_path=config.WIKI_CACHE_PATH,
            min_delay_sec=0.1,
        )
        chunks = chunk_text(article_text)
        with torch.no_grad():
          ranked_pairs = rank_chunks_dpr(
              row["question"], chunks, dpr, top_k=top_k_chunks
          )
        top_chunks = [c for c, _score in ranked_pairs]
        in_wiki_chunks = has_answer_in_passages(top_chunks, row["ground_truth"])
        wiki_found = bool(article_text.strip())
        num_wiki_chunks = len(chunks)
        top_wiki_scores = [round(s, 4) for _c, s in ranked_pairs]

        if top_chunks:
          wiki_user_prompt = format_evidence_user_prompt({
              "context_type": "wiki",
              "context_items": top_chunks,
              "question": row["question"],
          })
          wiki_cot = llm.generate_cot(
              {"system": COT_SYSTEM_PROMPT, "user": wiki_user_prompt},
              max_new_tokens=max_new_tokens,
          )
          wiki_ans = extract_final_answer(wiki_cot)
          final_has_tag = bool(
              re.search(r"Final Answer:\s*(.+)", wiki_cot, flags=re.IGNORECASE)
          )
        else:
          wiki_cot = ""
          wiki_ans = "I don't know"
          final_has_tag = True

        tier2_lat = time.time() - t2_start
        final_ans = wiki_ans
        final_cot = wiki_cot

      # --- Unbiased Base-Model Grading ---
      t_judge = time.time()
      eval_label, eval_source = grade_answer(
          row["question"], row["ground_truth"], final_ans, llm
      )
      judge_lat = time.time() - t_judge

      rec = {
          **row,
          "variant": variant_name,
          "baseline_answer": row.get("llm_answer", ""),
          "baseline_eval_label": row.get("eval_label", ""),
          "num_v3_kg_triples": len(kg_triples),
          "answer_in_v3_kg": kg_in_ctx,
          "tier1_cot": tier1_cot,
          "tier1_answer": tier1_ans,
          "tier1_has_final_tag": tier1_has_tag,
          "escalated_to_wiki": escalate,
          "wiki_article_found": wiki_found,
          "num_wiki_chunks": num_wiki_chunks,
          "top_wiki_scores": top_wiki_scores,
          "answer_in_wiki_chunks": in_wiki_chunks,
          "wiki_cot": wiki_cot,
          "wiki_answer": wiki_ans,
          "final_cot": final_cot,
          "final_has_final_tag": final_has_tag,
          "llm_answer": final_ans.lower(),
          "final_answer": final_ans,
          "eval_label": eval_label,
          "eval_source": eval_source,
          "tier1_latency_sec": round(tier1_lat, 3),
          "tier2_latency_sec": round(tier2_lat, 3),
          "judge_latency_sec": round(judge_lat, 3),
          "total_latency_sec": round(tier1_lat + tier2_lat, 3),
      }

      records.append(rec)
      outfile.write(json.dumps(rec, ensure_ascii=False) + "\n")
      outfile.flush()

  stats = summarize_records(records)
  tag_rate = (
      sum(bool(r.get("final_has_final_tag", False)) for r in records)
      / len(records)
      if records
      else 0.0
  )
  print(
      f"\n=== V3 [{split_name}] ({out_path}) | N={stats['n']} ===\n"
      f"Acc: {stats['acc']:.3f} | Hal: {stats['hal']:.3f} | "
      f"Miss: {stats['miss']:.3f} | Truth: {stats['truth']:.3f} | "
      f"EscRate: {stats['esc_rate']:.3f} | TagOK: {tag_rate:.3f} | "
      f"AvgLat: {stats['avg_lat']:.2f}s"
  )
  return stats


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Phase 5: Variant 3 Fine-Tuned Multi-Regime Hybrid CoT Evaluation."
  )
  parser.add_argument(
      "--splits", nargs="+", default=list(config.SPLITS), choices=config.SPLITS
  )
  parser.add_argument(
      "--adapter_path", type=Path, default=DEFAULT_ADAPTER_DIR
  )
  parser.add_argument(
      "--no_adapter",
      action="store_true",
      help="Run base Llama-3-8B-Instruct with COT_SYSTEM_PROMPT (zero-shot CoT control).",
  )
  parser.add_argument("--variant_name", type=str, default="v3-hybrid-cot")
  parser.add_argument("--dpr_one_hop", type=int, default=30)
  parser.add_argument("--top_k_chunks", type=int, default=3)
  parser.add_argument("--max_new_tokens", type=int, default=160)
  parser.add_argument("--load_in_4bit", action="store_true")
  parser.add_argument("--limit", type=int, default=None)
  parser.add_argument("--out_dir", type=Path, default=config.RESULT_DIR)
  parser.add_argument("--resume", action="store_true")
  args = parser.parse_args()

  adapter_path = None if args.no_adapter else args.adapter_path
  exact_kg_cache, norm_kg_cache = load_one_hop_cache(config.DBPEDIA_CACHE_PATH)
  print(
      f"Loaded KG one-hop cache: {len(exact_kg_cache)} exact / "
      f"{len(norm_kg_cache)} normalized entities"
  )
  wiki_cache = load_wiki_cache(config.WIKI_CACHE_PATH)
  print(f"Loaded Wikipedia cache: {len(wiki_cache)} articles")

  dpr = build_dpr_retriever()
  llm = PeftHFGenerator(
      model_id="meta-llama/Meta-Llama-3-8B-Instruct",
      adapter_path=adapter_path,
      load_in_4bit=args.load_in_4bit,
  )

  split_stats = [
      run_split_v3(
          split_name=s,
          llm=llm,
          dpr=dpr,
          exact_kg_cache=exact_kg_cache,
          norm_kg_cache=norm_kg_cache,
          wiki_cache=wiki_cache,
          out_dir=args.out_dir,
          variant_name=args.variant_name,
          dpr_one_hop=args.dpr_one_hop,
          top_k_chunks=args.top_k_chunks,
          max_new_tokens=args.max_new_tokens,
          limit=args.limit,
          resume=args.resume,
      )
      for s in args.splits
  ]

  total_n = sum(int(st["n"]) for st in split_stats)
  if total_n > 0:
    overall_acc = (
        sum(float(st["acc"]) * int(st["n"]) for st in split_stats) / total_n
    )
    overall_hal = (
        sum(float(st["hal"]) * int(st["n"]) for st in split_stats) / total_n
    )
    overall_miss = (
        sum(float(st["miss"]) * int(st["n"]) for st in split_stats) / total_n
    )
    overall_esc = (
        sum(float(st["esc_rate"]) * int(st["n"]) for st in split_stats) / total_n
    )
    print(
        f"\n=== {args.variant_name.upper()} OVERALL | N={total_n} ===\n"
        f"Acc: {overall_acc:.3f} | Hal: {overall_hal:.3f} | "
        f"Miss: {overall_miss:.3f} | Truth: {overall_acc - overall_hal:.3f} | "
        f"EscRate: {overall_esc:.3f}"
    )


if __name__ == "__main__":
  main()