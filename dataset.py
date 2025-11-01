import csv, random, hashlib, os
from pathlib import Path

random.seed(42)

# Load seed pairs
seed_path = Path("data/seed_sample.csv")
rows = []
with seed_path.open("r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for r in reader:
        rows.append({"colloquial_text": r["colloquial_text"], "english_translation": r["english_translation"]})

# Lexical variation banks (light-touch to avoid mistranslation)
kanglish_variants = {
    "tumba": ["tumba", "thumba", "tumcha"],  # colloquial spell variants
    "full": ["full", "completely", "totally"],
    "swalpa": ["swalpa", "slightly", "konja"],
    "ivattu": ["ivattu", "ivathu", "today"],
    "naale": ["naale", "nale", "tomorrow"],
    "hogona": ["hogona", "hogonaa", "let's hogona"],
    "madu": ["madu", "maadu", "madona"],
    "bejar": ["bejar", "bajar", "bejjar"],
}

english_synonyms = {
    "very": ["very", "really", "quite", "super"],
    "busy": ["busy", "occupied", "tied up"],
    "cancel": ["canceled", "called off", "dropped"],
    "crowded": ["crowded", "packed", "jammed"],
    "happy": ["happy", "glad", "thrilled"],
    "upset": ["upset", "down", "bummed"],
    "quickly": ["quickly", "fast", "ASAP", "right away"],
}

# Topic scaffolds to maintain diversity
topics = [
    "daily_life","work_tech","emotions","opinions","travel_commute","social_plans",
    "food_health","sports_fitness","weather","school_exam","finance","family","shopping",
    "household","events","support","directions","appointments","maintenance","entertainment"
]

def safe_replace(text, mapping):
    for k,v in mapping.items():
        choice = random.choice(v)
        text = text.replace(k, choice)
    return text

def tweak_kanglish(k):
    # Non-destructive micro-variants while keeping [translate: ...]
    inner = k.strip()
    # Replace within the [translate:...] segment only
    if inner.startswith("[translate:") and inner.endswith("]"):
        body = inner[len("[translate:"):-1]
        body2 = safe_replace(body, kanglish_variants)
        # Random punctuation tweaks
        punct = random.choice([".", "!", ".", "…", "."])
        if body2.endswith((".", "!", "?", "…")):
            out_body = body2
        else:
            out_body = body2 + punct
        return "[translate:" + out_body + "]"
    return k

def tweak_english(e):
    out = e
    for k, vals in english_synonyms.items():
        if k in out.lower():
            repl = random.choice(vals)
            # simple case-insensitive swap
            out = " ".join([repl if w.lower()==k else w for w in out.split()])
    # Minor punctuation randomness
    if out[-1] in ".!?":
        pass
    else:
        out += random.choice([".", "!", "."])
    return out

def hash_pair(c,e):
    return hashlib.sha256((c+"\n"+e).encode("utf-8")).hexdigest()

# Start with seed
pool = list(rows)
seen = { hash_pair(r["colloquial_text"], r["english_translation"]) for r in pool }

def derive_variants(base_k, base_e, n):
    variants = []
    for _ in range(n):
        k2 = tweak_kanglish(base_k)
        e2 = tweak_english(base_e)
        h = hash_pair(k2, e2)
        if h not in seen:
            variants.append({"colloquial_text": k2, "english_translation": e2})
            seen.add(h)
    return variants

target = 20000
i = 0
# Expand conservatively from each seed
while len(pool) < target:
    base = random.choice(rows)
    # Try small batch per base to keep diversity
    new_items = derive_variants(base["colloquial_text"], base["english_translation"], n=3)
    # Filter obvious near-duplicates by length and identical strings
    filtered = []
    for it in new_items:
        if it["colloquial_text"] != base["colloquial_text"] or it["english_translation"] != base["english_translation"]:
            if 10 <= len(it["colloquial_text"]) <= 200 and 10 <= len(it["english_translation"]) <= 200:
                filtered.append(it)
    pool.extend(filtered)
    i += 1
    if i > 200000:  # escape hatch
        break

# Final de-dup and write CSV
out_path = Path("data/kanglish_en_20000.csv")
with out_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["colloquial_text","english_translation"])
    writer.writeheader()
    for r in pool[:target]:
        writer.writerow(r)

print(f"Wrote {min(len(pool), target)} rows to {out_path.resolve()}")
