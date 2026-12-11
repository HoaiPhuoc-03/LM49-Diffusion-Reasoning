"""E0 (CPU): how the LLaDA-8B tokenizer handles the project's data.

Measures
- Han characters of the mid-term data (Dataset1_OCR labels): how many are a single token,
  tokens per character, encode/decode round-trip failures, and how ``[MASK]`` is tokenized.
- Sino-Vietnamese readings (dich_am_parallel.tsv): tokens per syllable.
- GSM8K prompt length with d1's training prompt (chat template + SYSTEM_PROMPT) vs max_prompt_length.
- hllj/vi_gsm8k: size, token length vs the English question, answer agreement, sample pairs to read.

Only the three tokenizer files are downloaded (no model weights, no trust_remote_code).

Usage (from the repo root):
    .venv/Scripts/python.exe poc/scripts/check_tokenizer_coverage.py --config configs/poc_cpu.json
"""
import argparse
import collections
import json
import random
import re
import statistics
import time
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# CJK Unified Ideographs + Extension A, compatibility ideographs, Extensions B-H (supplementary planes).
HAN_RE = re.compile(r"[㐀-䶿一-鿿豈-﫿\U00020000-\U0003134f]")
MASK_LABEL = "[MASK]"
GSM_ANSWER_RE = re.compile(r"####\s*(.+)$")


def is_han(ch):
    return bool(HAN_RE.fullmatch(ch))


def render_llada_chat(user_content, bos_token):
    """Render LLaDA-8B-Instruct's chat template for one user turn plus the generation prompt.

    Template (tokenizer_config.json, revision 08b83a6):
    bos + '<|start_header_id|>user<|end_header_id|>\\n\\n' + content|trim + '<|eot_id|>'
        + '<|start_header_id|>assistant<|end_header_id|>\\n\\n'
    Written out by hand because jinja2 is not installed in the CPU environment.
    """
    return (bos_token + "<|start_header_id|>user<|end_header_id|>\n\n" + user_content.strip()
            + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")


def split_label(label):
    """Split an OCR label into SinomChar tokens: '[MASK]' counts as one token, every other char as one."""
    out = []
    for i, part in enumerate(label.split(MASK_LABEL)):
        if i > 0:
            out.append(MASK_LABEL)
        out.extend(part)
    return out


def han_coverage(char_counts, encode, decode, top_k):
    """Tokenizer coverage of Han characters.

    char_counts: Counter of Han characters (occurrences in the corpus).
    encode: str -> list[int]; decode: list[int] -> str.
    """
    per_char = {}
    for ch in char_counts:
        ids = encode(ch)
        per_char[ch] = {"n_tokens": len(ids), "roundtrip_ok": decode(ids) == ch}
    distinct = len(per_char)
    occurrences = sum(char_counts.values())
    single = [c for c, v in per_char.items() if v["n_tokens"] == 1]
    split = [c for c, v in per_char.items() if v["n_tokens"] > 1]
    bad_roundtrip = [c for c, v in per_char.items() if not v["roundtrip_ok"]]

    def pct(part, whole):
        return round(100.0 * part / whole, 2) if whole else None

    top_split = sorted(split, key=lambda c: (-char_counts[c], c))[:top_k]
    return {
        "distinct_chars": distinct,
        "char_occurrences": occurrences,
        "pct_distinct_single_token": pct(len(single), distinct),
        "pct_occurrences_single_token": pct(sum(char_counts[c] for c in single), occurrences),
        "mean_tokens_per_distinct_char": round(statistics.mean(v["n_tokens"] for v in per_char.values()), 3)
        if distinct else None,
        "mean_tokens_per_occurrence": round(
            sum(per_char[c]["n_tokens"] * n for c, n in char_counts.items()) / occurrences, 3)
        if occurrences else None,
        "max_tokens_per_char": max((v["n_tokens"] for v in per_char.values()), default=None),
        "pct_distinct_roundtrip_mismatch": pct(len(bad_roundtrip), distinct),
        "roundtrip_mismatch_examples": bad_roundtrip[:top_k],
        "top_split_chars": [{"char": c, "count": char_counts[c], "n_tokens": per_char[c]["n_tokens"]}
                            for c in top_split],
    }


def length_stats(lengths, limit=None):
    """min / median / p95 / max of a list of ints, plus how many exceed `limit`."""
    if not lengths:
        return {"n": 0}
    s = sorted(lengths)
    p95 = s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]
    out = {"n": len(s), "min": s[0], "median": statistics.median(s), "p95": p95, "max": s[-1],
           "mean": round(statistics.mean(s), 1)}
    if limit is not None:
        over = sum(1 for x in s if x > limit)
        out.update({"limit": limit, "n_over_limit": over, "pct_over_limit": round(100.0 * over / len(s), 2)})
    return out


def gsm_gold(answer_text):
    m = GSM_ANSWER_RE.search(answer_text.strip())
    return m.group(1).strip().replace(",", "") if m else None


def question_numbers(text):
    """Multiset of digit strings in a question, ignoring '.'/',' between digits (1,000 == 1.000 == 1000)."""
    return collections.Counter(re.findall(r"\d+", re.sub(r"(?<=\d)[.,](?=\d)", "", text)))


def same_number(a, b):
    try:
        return float(str(a).replace(",", "")) == float(str(b).replace(",", ""))
    except (TypeError, ValueError):
        return str(a).strip() == str(b).strip()


# ----- I/O -----

def load_config(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fetch_tokenizer(cfg):
    from huggingface_hub import hf_hub_download

    paths = {name: Path(hf_hub_download(cfg["tokenizer_repo"], name, revision=cfg["tokenizer_revision"]))
             for name in cfg["tokenizer_files"]}
    return paths


def fetch_gsm8k(cfg):
    out_dir = REPO_ROOT / cfg["gsm8k_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {}
    for split in ("train", "test"):
        path = out_dir / f"{split}.jsonl"
        if not path.exists():
            urllib.request.urlretrieve(f"{cfg['gsm8k_base_url']}/{split}.jsonl", path)
        with open(path, encoding="utf-8") as f:
            data[split] = [json.loads(line) for line in f if line.strip()]
    return data


def fetch_vi_gsm8k(cfg):
    from huggingface_hub import hf_hub_download

    data = {}
    for name in cfg["vi_gsm8k_files"]:
        path = hf_hub_download(cfg["vi_gsm8k_repo"], name, repo_type="dataset", revision=cfg["vi_gsm8k_revision"])
        with open(path, encoding="utf-8") as f:
            data[name] = json.load(f)
    return data


def load_midterm(zip_path):
    """OCR labels (Dataset1_OCR/*/rec_gt.txt) and Han/reading pairs (*_dich_am_parallel.tsv)."""
    labels, pairs = [], []
    with zipfile.ZipFile(zip_path) as z:
        for name in sorted(z.namelist()):
            if name.endswith("/rec_gt.txt") and "/Dataset1_OCR/" in name:
                for line in z.read(name).decode("utf-8-sig").splitlines():
                    parts = line.split("\t")
                    if len(parts) == 2 and parts[1].strip():
                        labels.append(parts[1].strip())
            elif name.endswith("_dich_am_parallel.tsv"):
                lines = z.read(name).decode("utf-8-sig").splitlines()
                for line in lines[1:]:  # header: ID, HanNom, DichAm
                    parts = line.split("\t")
                    if len(parts) >= 3:
                        pairs.append({"id": parts[0], "han": parts[1], "reading": parts[2]})
    return labels, pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "poc_cpu.json"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    random.seed(cfg["seed"])
    t0 = time.perf_counter()

    from tokenizers import Tokenizer

    tok_paths = fetch_tokenizer(cfg)
    tok = Tokenizer.from_file(str(tok_paths["tokenizer.json"]))
    with open(tok_paths["tokenizer_config.json"], encoding="utf-8") as f:
        tok_cfg = json.load(f)
    bos = tok_cfg["bos_token"]

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    def decode(ids):
        return tok.decode(ids, skip_special_tokens=False)

    result = {"config": {k: v for k, v in cfg.items() if not k.startswith("_")},
              "tokenizer": {"vocab_size": tok.get_vocab_size(with_added_tokens=True),
                            "bos_token": bos, "eos_token": tok_cfg.get("eos_token")}}

    # --- Mid-term data: Han characters and [MASK] ---
    labels, pairs = load_midterm(REPO_ROOT / cfg["midterm_zip"])
    label_tokens = [t for lab in labels for t in split_label(lab)]
    n_mask = sum(1 for t in label_tokens if t == MASK_LABEL)
    han_counts = collections.Counter(t for t in label_tokens if t != MASK_LABEL and is_han(t))
    other = collections.Counter(t for t in label_tokens if t != MASK_LABEL and not is_han(t))
    running_tokens = sum(len(encode(lab.replace(MASK_LABEL, ""))) for lab in labels)
    running_han = sum(han_counts.values())
    mask_ids = encode(MASK_LABEL)
    vocab = tok.get_vocab(with_added_tokens=True)
    result["midterm_han"] = {
        "n_labels": len(labels),
        "n_label_tokens": len(label_tokens),
        "n_mask": n_mask,
        "non_han_label_chars": dict(other.most_common(20)),
        **han_coverage(han_counts, encode, decode, cfg["top_k_split_chars"]),
        "running_text_tokens_per_han_char": round(running_tokens / running_han, 3) if running_han else None,
        "mask_label_token_ids": mask_ids,
        "mask_label_tokens": [tok.id_to_token(i) for i in mask_ids],
        "mask_label_is_single_token": len(mask_ids) == 1,
        "mdm_mask_token_id": vocab.get("<|mdm_mask|>"),
    }

    # --- Mid-term data: Sino-Vietnamese readings ---
    syllables = [s for p in pairs for s in p["reading"].split()]
    reading_tokens = sum(len(encode(p["reading"])) for p in pairs)
    pair_han = sum(sum(1 for ch in p["han"] if is_han(ch)) for p in pairs)
    result["midterm_reading"] = {
        "n_pairs": len(pairs),
        "n_syllables": len(syllables),
        "han_chars_in_pairs": pair_han,
        "tokens_per_syllable": round(reading_tokens / len(syllables), 3) if syllables else None,
        "pair_prompt_tokens": length_stats([len(encode(p["han"])) + len(encode(p["reading"])) for p in pairs]),
    }

    # --- GSM8K prompt length with d1's training prompt ---
    gsm = fetch_gsm8k(cfg)
    limit = cfg["max_prompt_length"]
    gsm_out = {}
    for split, rows in gsm.items():
        lengths = [len(encode(render_llada_chat(cfg["system_prompt"] + "\n\n" + r["question"], bos)))
                   for r in rows]
        stats = length_stats(lengths, limit)
        stats["indices_over_limit"] = [i for i, n in enumerate(lengths) if n > limit]
        gsm_out[split] = stats
    result["gsm8k_prompt_tokens"] = gsm_out
    result["gsm8k_prompt_example"] = render_llada_chat(cfg["system_prompt"] + "\n\n" + gsm["train"][0]["question"], bos)

    # --- vi_gsm8k ---
    vi = fetch_vi_gsm8k(cfg)
    vi_out = {}
    for name, rows in vi.items():
        en_rows = gsm["train"] if "train" in name else gsm["test"]
        idx_ok = sum(1 for r in rows if 0 <= r.get("index", -1) < len(en_rows))
        agree, numbers_equal, ratios, flagged = 0, 0, [], []
        for r in rows:
            i = r.get("index", -1)
            if not 0 <= i < len(en_rows):
                continue
            en = en_rows[i]
            agree += same_number(r.get("answer"), gsm_gold(en["answer"]))
            numbers_equal += question_numbers(r["question"]) == question_numbers(en["question"])
            ratio = len(encode(r["question"])) / max(1, len(encode(en["question"])))
            ratios.append(ratio)
            if ratio > cfg["vi_len_ratio_flag"]:
                flagged.append({"index": i, "token_ratio": round(ratio, 2)})
        vi_out[name] = {
            "n_rows": len(rows),
            "fields": sorted(rows[0].keys()) if rows else [],
            "n_index_matched_to_english": idx_ok,
            "pct_answer_equal_to_english_gold": round(100.0 * agree / idx_ok, 2) if idx_ok else None,
            "pct_question_numbers_equal_to_english": round(100.0 * numbers_equal / idx_ok, 2) if idx_ok else None,
            "len_ratio_flag": cfg["vi_len_ratio_flag"],
            "n_flagged_too_long": len(flagged),
            "flagged_too_long": flagged[:20],
            "question_token_ratio_vi_over_en": length_stats([round(x, 3) for x in ratios]),
            "vi_question_tokens": length_stats([len(encode(r["question"])) for r in rows]),
            "vi_prompt_tokens_d1_template": length_stats(
                [len(encode(render_llada_chat(cfg["system_prompt"] + "\n\n" + r["question"], bos))) for r in rows],
                limit),
        }
    train_rows = vi[cfg["vi_gsm8k_files"][0]]
    sample = random.Random(cfg["seed"]).sample(range(len(train_rows)), cfg["n_vi_samples"])
    vi_out["samples_for_reading"] = [
        {"index": train_rows[i].get("index"), "vi_question": train_rows[i]["question"],
         "vi_explanation": train_rows[i].get("explanation"), "vi_answer": train_rows[i].get("answer"),
         "en_question": gsm["train"][train_rows[i]["index"]]["question"],
         "en_gold": gsm_gold(gsm["train"][train_rows[i]["index"]]["answer"])}
        for i in sorted(sample)
    ]
    result["vi_gsm8k"] = vi_out
    result["wall_seconds"] = round(time.perf_counter() - t0, 2)

    out_dir = REPO_ROOT / cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    full_path = out_dir / "e0_tokenizer_full.json"
    evidence_path = REPO_ROOT / cfg["evidence_path"]
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    summary = json.loads(json.dumps(result))
    for split in summary["gsm8k_prompt_tokens"].values():  # keep the committed file small
        split["indices_over_limit"] = split["indices_over_limit"][:50]
    with open(evidence_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("vi_gsm8k", "gsm8k_prompt_example")},
                     ensure_ascii=False, indent=1)[:6000])
    print("wrote", full_path, "and", evidence_path)


if __name__ == "__main__":
    main()
