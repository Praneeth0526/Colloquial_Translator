import pandas as pd
import random

# Load existing CSV
csv_path = "data/Kanglish_Combined.csv"
df = pd.read_csv(csv_path)

# Small Kanglish pattern samples to mix and expand
subjects = ["Naale", "Ivattu", "Ninna", "Weekend", "Avnu", "Avlu", "Namma team", "Office alli", "Home nalli", "Boss",
            "Project", "Weather", "Server", "Meeting"]
verbs = ["ide", "aaytu", "madona", "fix madbeku", "start madona", "update maadu", "cancel aaytu", "barona",
         "check maadu", "confirm maadu", "upload maadu", "share maadu"]
objects = ["report", "plan", "trip", "file", "agenda", "task", "policy", "issue", "work", "coffee break",
           "festival prep", "movie night", "data backup"]

# English translation fragments
eng_starters = ["Let’s", "We should", "It seems", "There’s", "I think", "Can you", "They said", "He told me",
                "She plans to", "We decided to"]
eng_actions = ["finish the report", "cancel the plan", "go for a trip", "send the file", "share the agenda",
               "complete the task", "revise the policy", "fix the issue", "relax a bit", "take a short break"]


def generate_kanglish_pair():
    """Generate a random Kanglish-English sentence pair."""
    subject = random.choice(subjects)
    verb = random.choice(verbs)
    obj = random.choice(objects)

    kanglish = f"{subject} {obj} {verb}."

    eng_start = random.choice(eng_starters)
    eng_action = random.choice(eng_actions)
    english = f"{eng_start} {eng_action}."

    return kanglish, english


# Number of new rows to add
num_new_rows = 200  # You can adjust this
new_data = [generate_kanglish_pair() for _ in range(num_new_rows)]

# Create a DataFrame for new rows
new_df = pd.DataFrame(new_data, columns=["colloquial_text", "english_translation"])

# Append new data to existing DataFrame
updated_df = pd.concat([df, new_df], ignore_index=True)

# Save the updated file
output_path = "data/Kanglish_Combined_Updated.csv"
updated_df.to_csv(output_path, index=False, encoding="utf-8")

print(f"✅ Added {num_new_rows} new rows successfully!")
print(f"💾 File saved as: {output_path}")
