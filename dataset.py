import csv
import random

# --- 1. Define Templates and Placeholders ---

# [KN_PHRASE] will be a Kannada fragment
# [EN_NOUN] [EN_VERB] [EN_ADJ] will be English words

templates = [
    # --- Category: Tech / Work ---
    {
        "colloquial": "Ee [EN_NOUN] full [EN_ADJ] ide, check maadu.",
        "english": "This [EN_NOUN] is really [EN_ADJ], please check it."
    },
    {
        "colloquial": "Naale [EN_NOUN] ide, [EN_VERB] madbeku.",
        "english": "There's a [EN_NOUN] tomorrow, we have to [EN_VERB] it."
    },
    {
        "colloquial": "Nange aa [EN_NOUN] [EN_VERB] maadu.",
        "english": "Please [EN_VERB] me that [EN_NOUN]."
    },
    {
        "colloquial": "[EN_NOUN] [EN_VERB] maadi, nanage ping maadi.",
        "english": "After you [EN_VERB] the [EN_NOUN], ping me."
    },
    {
        "colloquial": "Ee [EN_NOUN] deploy aagideya?",
        "english": "Has this [EN_NOUN] been deployed?"
    },
    {
        "colloquial": "[EN_NOUN] down ide, [EN_NOUN_2] team ge update maadu.",
        "english": "The [EN_NOUN] is down, update the [EN_NOUN_2] team."
    },
    {
        "colloquial": "Morning stand-up [EN_VERB] madlilla.",
        "english": "I didn't [EN_VERB] the morning stand-up."
    },

    # --- Category: Social / Daily Life ---
    {
        "colloquial": "Weekend en plan? [EN_VERB] madona.",
        "english": "What's the plan for the weekend? Let's [EN_VERB]."
    },
    {
        "colloquial": "Avanu totally [EN_ADJ] aagidaane.",
        "english": "He is totally [EN_ADJ]."
    },
    {
        "colloquial": "Traffic full [EN_ADJ] ide, late aaguthe.",
        "english": "The traffic is fully [EN_ADJ], I'll be late."
    },
    {
        "colloquial": "[EN_NOUN] [EN_VERB] maadide, 10 minutes baruthe.",
        "english": "I just [EN_VERB]ed the [EN_NOUN], it will be here in 10 minutes."
    },
    {
        "colloquial": "Aa [EN_NOUN] super aagittu, full [EN_ADJ].",
        "english": "That [EN_NOUN] was super, fully [EN_ADJ]."
    },
    {
        "colloquial": "Call [EN_VERB] aaythu, [EN_NOUN] issue.",
        "english": "The call [EN_VERB]ed, it's a [EN_NOUN] issue."
    },
    {
        "colloquial": "Naanu [EN_NOUN] ge reach aade.",
        "english": "I reached the [EN_NOUN]."
    },
    {
        "colloquial": "[EN_NOUN] book maadiya?",
        "english": "Did you book the [EN_NOUN]?"
    }
]

# --- 2. Define Word Lists ---

# You can expand these lists infinitely for more diversity
english_nouns = [
    "file", "code", "server", "app", "feature", "bug", "task", "meeting",
    "presentation", "build", "deploy", "review", "call", "network",
    "movie", "weekend", "plan", "party", "food", "ticket", "office",
    "team", "database", "report", "email", "client"
]

english_verbs = [
    "push", "pull", "commit", "deploy", "test", "debug", "check", "forward",
    "update", "review", "join", "miss", "chill", "hangout", "order",
    "book", "cancel", "drop", "postpone", "send", "attend"
]

english_adjectives = [
    "confused", "buggy", "slow", "fast", "ready", "done", "jammed",
    "pending", "complete", "busy", "free", "late", "early", "super",
    "awesome", "boring", "tasty"
]

# --- 3. Generate the Dataset ---

def generate_dataset(filename="colloquial_dataset.csv", rows=1000):
    print(f"Generating {rows} rows into {filename}...")
    
    with open(filename, mode='w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        
        # Write the header
        writer.writerow(["colloquial_text", "english_translation"])
        
        for _ in range(rows):
            # Choose a random template
            template = random.choice(templates)
            
            # Get random words
            en_noun = random.choice(english_nouns)
            en_verb = random.choice(english_verbs)
            en_adj = random.choice(english_adjectives)
            
            # Handle templates that might need a second, different noun
            en_noun_2 = random.choice(english_nouns)
            while en_noun_2 == en_noun:
                en_noun_2 = random.choice(english_nouns)
            
            # Populate the templates
            colloquial = template["colloquial"].replace("[EN_NOUN_2]", en_noun_2)
            colloquial = colloquial.replace("[EN_NOUN]", en_noun)
            colloquial = colloquial.replace("[EN_VERB]", en_verb)
            colloquial = colloquial.replace("[EN_ADJ]", en_adj)
            
            english = template["english"].replace("[EN_NOUN_2]", en_noun_2)
            english = english.replace("[EN_NOUN]", en_noun)
            english = english.replace("[EN_VERB]", en_verb)
            # Handle verb conjugation simply
            if "[EN_VERB]ed" in english:
                english = english.replace("[EN_VERB]ed", f"{en_verb}ed")
            else:
                english = english.replace("[EN_VERB]", en_verb)
            english = english.replace("[EN_ADJ]", en_adj)
            
            # Write the row
            writer.writerow([colloquial, english])
            
    print(f"Successfully generated {filename}!")

# --- Run the generator ---
if __name__ == "__main__":
    generate_dataset(filename="colloquial_dataset.csv", rows=1000)