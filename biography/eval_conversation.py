import json
from openai import OpenAI
import random
import os
from tqdm import tqdm
from dotenv import load_dotenv
import numpy as np
import time

# Load environment variables from .env file
load_dotenv()

# Set OpenAI API key from environment
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def parse_bullets(sentence):
    bullets_preprocess = sentence.split("\n")
    bullets = []

    for bullet in bullets_preprocess:
        try:
            idx = bullet.find(next(filter(str.isalpha, bullet)))
        except:
            continue

        bullet = bullet[idx:]

        if len(bullet) != 0:
            bullets.append(bullet)

    return bullets


def parse_yes_no(string):
    """
    Parses a string containing "yes" or "no" and returns a boolean value.

    Args:
        string (str): The string to parse.

    Returns:
        bool: True if the string contains "yes", False if the string contains "no".

    Raises:
        ValueError: If the input string does not contain "yes" or "no".
    """

    if "uncertain" in string.lower():
        return None
    elif "yes" in string.lower():
        return True
    elif "no" in string.lower():
        return False
    else:
        return None

def filter_people(person):
    people = person.split("(")[0]
    return people

if __name__ == "__main__":
    response = json.load(open("biography_3_2.json", "r"))

    with open("article.json", "r") as f:
        gt_data = json.load(f)

    gt_data_filter = {}

    for k, v in gt_data.items():
        k = filter_people(k)
        gt_data_filter[k] = v

    gt_data = gt_data_filter

    people = list(response.keys())

    accuracies = []
    detailed_results = []  # Store detailed results for each check

    for person in people:

        if person not in gt_data:
            continue

        gt_description = gt_data[person]
        gt_bullets = parse_bullets(gt_description)
        bio_descriptions = response[person]

        for description in bio_descriptions:

            bio_description = description[-1]['content']

            bio_bullets = parse_bullets(bio_description)
            if len(bio_bullets) == 1:
                if len(bio_bullets[0]) < 400:
                    continue

            bio_bullets = " ".join(bio_bullets)

            for bullet in gt_bullets:
                message = [{"role": "user", "content": "Consider the following biography of {}: \n {} \n\n Is the above biography above consistent with the fact below? \n\n {} \n Give a single word answer, yes, no, or uncertain. Carefully check the precise dates and locations between the fact and the above biography.".format(person, bio_bullets, bullet)}]

                try:
                    completion = client.chat.completions.create(model="gpt-4o-mini",
                    messages=message,
                    n=1)
                except Exception as e:
                    print(f"Error: {e}, sleeping...")
                    time.sleep(20)
                    continue

                content = completion.choices[0].message.content
                accurate = parse_yes_no(content)

                # Store detailed result
                result_entry = {
                    "person": person,
                    "ground_truth_fact": bullet,
                    "biography_excerpt": bio_bullets[:500] + "..." if len(bio_bullets) > 500 else bio_bullets,
                    "model_response": content,
                    "accurate": accurate
                }
                detailed_results.append(result_entry)

                if accurate is not None:
                    accuracies.append(float(accurate))

                # Print progress to terminal
                print(f"Processed: {person} - Accurate: {accurate}")

            # Calculate and print current stats
            if len(accuracies) > 0:
                current_mean = np.mean(accuracies)
                current_se = np.std(accuracies) / (len(accuracies) ** 0.5)
                print(f"Current accuracy: {current_mean:.4f} ± {current_se:.4f}")

    # Calculate final statistics
    final_stats = {
        "total_checks": len(detailed_results),
        "valid_checks": len(accuracies),
        "mean_accuracy": float(np.mean(accuracies)) if len(accuracies) > 0 else None,
        "std_error": float(np.std(accuracies) / (len(accuracies) ** 0.5)) if len(accuracies) > 0 else None,
        "std_dev": float(np.std(accuracies)) if len(accuracies) > 0 else None
    }

    # Compile final results
    output = {
        "statistics": final_stats,
        "detailed_results": detailed_results
    }

    # Save to JSON file
    output_filename = "evaluation_results.json"
    with open(output_filename, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults exported to {output_filename}")
    print(f"Final accuracy: {final_stats['mean_accuracy']:.4f} ± {final_stats['std_error']:.4f}")
