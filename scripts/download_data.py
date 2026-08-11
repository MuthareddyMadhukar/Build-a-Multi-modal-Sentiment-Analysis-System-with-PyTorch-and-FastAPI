import os
import random
import pandas as pd
from PIL import Image, ImageDraw

def setup_directories():
    dirs = [
        "data/raw/images",
        "data/raw/texts",
        "data/train",
        "data/val",
        "data/test"
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

def generate_synthetic_data(num_samples=1000):
    setup_directories()
    
    # Define text corpus per sentiment class
    pos_texts = [
        "I love this product!",
        "Amazing experience, highly recommended!",
        "This is the best thing ever!",
        "So happy and joyful today!",
        "Absolutely fantastic and wonderful!",
        "Great quality and super fast delivery!",
        "Outstanding service and perfect performance!",
        "Awesome work, love the design!",
        "Incredibly satisfied with this purchase.",
        "Beautifully crafted and excellent usability!"
    ]
    
    neg_texts = [
        "I hate this product!",
        "Terrible experience, would not recommend.",
        "This is the worst thing ever!",
        "So disappointed and angry today.",
        "Absolutely horrible and awful!",
        "Bad quality and very slow delivery.",
        "Dreadful service and useless performance.",
        "Awful work, hate the design.",
        "Incredibly dissatisfied with this purchase.",
        "Poorly crafted and terrible usability."
    ]
    
    neu_texts = [
        "I bought this product yesterday.",
        "It is a standard item in the store.",
        "The packaging is simple and grey.",
        "This is a basic product for daily use.",
        "An average experience, nothing special.",
        "It works as expected, normal behavior.",
        "We received the delivery this morning.",
        "The design is plain and regular.",
        "This fits the standard description.",
        "It has a moderate level of performance."
    ]
    
    label_map = {"negative": 0, "neutral": 1, "positive": 2}
    records = []
    
    # Open labelResultAll.txt for writing in data/raw
    label_file_path = "data/raw/labelResultAll.txt"
    
    with open(label_file_path, "w", encoding="utf-8") as lf:
        # Write headers
        lf.write("ID\ttext_\timage_\n")
        
        for i in range(1, num_samples + 1):
            # Select random combinations of text and image sentiments
            # We want to represent standard cases, neutral cases, and sarcasm/contradiction
            scenario = random.choices(
                ["pos-pos", "neg-neg", "neu-neu", "pos-neg", "neg-pos", "neu-pos", "neu-neg", "pos-neu", "neg-neu"],
                weights=[30, 30, 20, 5, 5, 3, 3, 2, 2],
                k=1
            )[0]
            
            t_label, img_label = scenario.split("-")
            
            # Map sentiment labels to positive, neutral, negative names for the file
            t_name = "positive" if t_label == "pos" else "negative" if t_label == "neg" else "neutral"
            img_name = "positive" if img_label == "pos" else "negative" if img_label == "neg" else "neutral"
            
            # Write to labelResultAll.txt
            lf.write(f"{i}\t{t_name}\t{img_name}\n")
            
            # Select text content
            if t_label == "pos":
                text = random.choice(pos_texts)
            elif t_label == "neg":
                text = random.choice(neg_texts)
            else:
                text = random.choice(neu_texts)
                
            # Create text file
            txt_path = f"data/raw/texts/{i}.txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(text)
                
            # Create image
            img_path = f"data/raw/images/{i}.jpg"
            img = Image.new("RGB", (224, 224), color=(240, 240, 240))
            draw = ImageDraw.Draw(img)
            
            # Draw color-coded blocks/shapes to represent image sentiment
            if img_label == "pos":
                # Green block/circle for positive
                draw.ellipse([40, 40, 180, 180], fill=(50, 200, 50), outline=(30, 150, 30))
            elif img_label == "neg":
                # Red block/circle for negative
                draw.ellipse([40, 40, 180, 180], fill=(200, 50, 50), outline=(150, 30, 30))
            else:
                # Grey block/circle for neutral
                draw.ellipse([40, 40, 180, 180], fill=(128, 128, 128), outline=(100, 100, 100))
                
            img.save(img_path)
            
            # Compute overall sentiment label
            # Rule:
            # - If both positive: Positive (2)
            # - If both negative: Negative (0)
            # - If both neutral: Neutral (1)
            # - Contradictions (pos/neg, neg/pos): Negative (0) - represents frustrated sarcasm
            # - One neutral, one pos/neg: the non-neutral sentiment wins
            if t_name == "positive" and img_name == "positive":
                overall = 2
            elif t_name == "negative" and img_name == "negative":
                overall = 0
            elif t_name == "neutral" and img_name == "neutral":
                overall = 1
            elif (t_name == "positive" and img_name == "negative") or (t_name == "negative" and img_name == "positive"):
                overall = 0  # Sarcasm / frustration -> negative sentiment overall
            elif t_name == "neutral":
                overall = label_map[img_name]
            elif img_name == "neutral":
                overall = label_map[t_name]
            else:
                overall = 1
                
            records.append({
                "id": i,
                "text": text,
                "image_path": img_path,
                "text_label": label_map[t_name],
                "image_label": label_map[img_name],
                "label": overall
            })
            
    # Convert to DataFrame
    df = pd.DataFrame(records)
    
    # Shuffle and split into Train (80%), Val (10%), Test (10%)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    train_size = int(0.8 * len(df))
    val_size = int(0.1 * len(df))
    
    train_df = df.iloc[:train_size].reset_index(drop=True)
    val_df = df.iloc[train_size:train_size+val_size].reset_index(drop=True)
    test_df = df.iloc[train_size+val_size:].reset_index(drop=True)
    
    # Save split dataframes for training
    train_df.to_csv("data/train.csv", index=False)
    val_df.to_csv("data/val.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)
    
    print(f"Data generation complete! Saved {len(train_df)} train, {len(val_df)} val, {len(test_df)} test samples.")

if __name__ == "__main__":
    generate_synthetic_data()
