#!/usr/bin/env python3
"""Generates prompts.json for the MoE trace collection harness.

Deterministic (seeded) so the dataset is reproducible. Each prompt has:
  name, domain, max_tokens, temperature, messages (OpenAI chat format).
Long-context prompts get a deterministic filler body of ~N tokens.
"""
import json
import random

rng = random.Random(42)


def filler(n_words, seed_text):
    """Deterministic pseudo-natural filler: shuffled seed sentences."""
    words = seed_text.split()
    out = []
    while sum(len(w.split()) for w in out) < n_words:
        rng.shuffle(words)
        out.append(" ".join(words[: rng.randint(12, 28)]) + ".")
    return " ".join(out)


SEED = ("The archive of the observatory holds logs of every night shift "
        "recording temperature humidity wind and the state of each dome "
        "motor along with handwritten remarks about seeing conditions and "
        "passing clouds that interrupted the exposures of distant clusters")


def chat(system, user):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    return msgs


P = []

# --- code ---
P.append(("py_algo", "code", 320, chat(None,
    "Write a Python generator function that merges two sorted iterators "
    "lazily without materializing either. Include docstring, type hints and "
    "three short usage examples.")))
P.append(("cpp_queue", "code", 300, chat(None,
    "Implement a single-producer single-consumer lock-free ring buffer in "
    "modern C++ using std::atomic. Explain the memory ordering choices "
    "briefly after the code.")))
P.append(("js_debounce", "code", 280, chat(None,
    "Write a JavaScript debounce utility with leading and trailing options, "
    "then show two unit tests for it using plain asserts.")))
P.append(("sql_opt", "code", 256, chat(None,
    "A Postgres query joining orders(10M rows) to customers(1M rows) on "
    "customer_id is slow: it does a seq scan on orders. List the concrete "
    "steps to diagnose and fix it, with example SQL.")))
P.append(("py_debug", "code", 280, chat(None,
    "Why does this code sometimes print `[]` on Python 3.12?\n"
    "```python\nimport asyncio\nasync def f():\n    tasks = [asyncio.ensure_future(g()) for _ in range(3)]\n    print([t.result() for t in tasks])\nasync def g(): return 1\nasyncio.run(f())\n```\n"
    "Explain the exception and show the fix.")))

# --- creative ---
P.append(("story_lighthouse", "creative", 320, chat(None,
    "Write a short atmospheric story (about 250 words) about a lighthouse "
    "keeper who finds an unsigned letter in the tide drawer.")))
P.append(("poem_autumn", "creative", 256, chat(None,
    "Write a 16-line poem about the first frost in a small town, in free "
    "verse, avoiding rhyme.")))
P.append(("essay_remote", "creative", 300, chat(None,
    "Write a short essay (3 paragraphs) arguing that remote work changes "
    "the sociology of a workplace, with one concrete example per paragraph.")))

# --- math / logic ---
P.append(("math_prob", "math", 320, chat(None,
    "A bag has 4 red and 6 blue balls. Three balls are drawn without "
    "replacement. Compute the probability that the third ball is red given "
    "that the first was red. Show every step.")))
P.append(("math_geom", "math", 300, chat(None,
    "Derive the variance of a geometric distribution with success "
    "probability p (number of trials until first success). Use the "
    "moment-generating or direct-sum approach and box the result.")))
P.append(("logic_knights", "math", 280, chat(None,
    "On an island of knights (always truthful) and knaves (always lying), "
    "A says 'B is a knave', B says 'A and I are of the same type'. Determine "
    "the types of A and B with full reasoning.")))

# --- QA / science ---
P.append(("qa_dns", "qa", 256, chat(None,
    "Explain step by step what happens when a browser resolves a new domain "
    "name: cache layers, recursive resolver, root/TLD/authoritative servers, "
    "and where DNSSEC fits.")))
P.append(("qa_photo", "qa", 280, chat(None,
    "Compare photosynthesis and cellular respiration in a table of key "
    "differences (location, inputs, outputs, energy role), then explain in "
    "two sentences why plants still respire.")))
P.append(("qa_btree", "qa", 256, chat(None,
    "Compare B-tree and LSM-tree storage engines: read/write amplification, "
    "compaction, and when each is preferable. Give one database example of "
    "each.")))

# --- translation ---
P.append(("tr_en_ru", "translate", 300, chat(None,
    "Translate into Russian, keeping the technical register: 'The prefetcher "
    "issues a read for the cache block two instructions ahead of the demand "
    "load; when the prediction is wrong, the eviction of a useful line "
    "costs more than the miss it was meant to hide.'")))
P.append(("tr_ru_en", "translate", 300, chat(None,
    "Переведи на английский, сохранив стиль: «Смесовая модель экспертов "
    "держит в видеопамяти лишь малую часть весов, а остальные подгружает "
    "из оперативной памяти по мере того, как маршрутизатор выбирает "
    "активные эксперты для каждого токена».")))

# --- summarization / extraction (medium input) ---
P.append(("summarize", "summary", 256, chat(None,
    "Summarize the following note in three bullet points, keeping all "
    "numbers:\n\n" + filler(400, SEED))))
P.append(("extract_json", "summary", 256, chat(None,
    "Extract every numeric measurement (value, unit, what it describes) "
    "from the text below into a JSON array of objects:\n\n"
    + filler(300, SEED))))

# --- long context (~2-4k tokens prefill) ---
P.append(("longctx_bug", "longctx", 256, chat(None,
    "Below is a long system log. Somewhere in it a line reports a "
    "temperature above 90 degrees. Quote that line and the line right "
    "after it.\n\n" + filler(2500, SEED +
    " CRITICAL dome motor 3 temperature 97.4C exceeds safe threshold"))))
P.append(("longctx_doc", "longctx", 256, chat(None,
    "The text below is an observatory archive excerpt. In two sentences, "
    "describe what kinds of events interrupted observations and how they "
    "were recorded.\n\n" + filler(3200, SEED))))

# --- multi-turn dialogue ---
P.append(("dialogue", "dialogue", 280, [
    {"role": "user", "content": "I'm designing a cache for a data stream where keys repeat with strong recency bias. Which eviction policy should I start with?"},
    {"role": "assistant", "content": "Start with LRU: recency bias makes recently used keys the most likely to be reused, and LRU is simple and well understood. Measure its hit rate before trying anything fancier."},
    {"role": "user", "content": "Hit rate is 71% and the stream also has weekly bursts of scanning. What adjustments would you try and in what order?"},
]))
P.append(("roleplay", "dialogue", 280, chat(
    "You are a strict code reviewer who answers in at most five sentences.",
    "def f(x):\n    return eval(x)\n\nReview this function.")))

# --- reasoning ---
P.append(("cot_physics", "reasoning", 320, chat(None,
    "A 2 kg block slides down a 30 degree frictionless ramp from rest. "
    "How far along the ramp does it travel in 1.5 seconds, and what is its "
    "speed then? Solve step by step (g = 9.8 m/s^2).")))
P.append(("plan_trip", "reasoning", 300, chat(None,
    "Plan a 3-day city itinerary for a traveler who hates museums, loves "
    "street food, walks at most 15 km/day, and has one rainy day (day 2). "
    "Format as a day-by-day list with rough times.")))

# --- formatting ---
P.append(("json_recipe", "format", 300, chat(None,
    "Give a recipe for a vegetarian dinner for two as strict JSON with "
    "keys: name, servings, ingredients (array of {item, amount}), steps "
    "(array of strings). No prose outside the JSON.")))

prompts = [
    {"name": n, "domain": d, "max_tokens": m, "temperature": 0.0,
     "messages": c if isinstance(c, list) else c}
    for (n, d, m, c) in P
]

with open("prompts.json", "w") as f:
    json.dump(prompts, f, ensure_ascii=False, indent=1)
print(f"{len(prompts)} prompts written")
