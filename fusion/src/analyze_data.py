
import pandas as pd
import os

def analyze_dataset(csv_path):
    print(f"Analyzing {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    print(f"Total rows: {len(df)}")
    print("-" * 30)

    # Resolve column names so this works across dataset versions.
    # Old dataset uses 'Final_Hate_Label'/'Meme_Meme_Category';
    # the released dataset uses 'Hate Label'/'Meme Label'.
    def pick(candidates):
        for name in candidates:
            if name in df.columns:
                return name
        return None

    img_col = pick(['Image Path', 'image_path'])
    text_col = pick(['OCR Text', 'ocr_text'])
    hate_col = pick(['Final_Hate_Label', 'Hate Label', 'hate_label'])
    hate_ann_col = pick(['Final_Hate_Annotation'])
    protected_col = pick(['Final_Protected_Categories', 'Protected Categories'])
    attack_col = pick(['Final_Attack_Type', 'Attack Type'])
    meme_col = pick(['Meme_Meme_Category', 'Meme Label', 'meme_label'])
    subcat_col = pick(['Meme_Meme_Subcategory', 'Meme Subcategory'])

    # Hate Label Analysis
    if hate_col:
        print(f"{hate_col} Distribution:")
        print(df[hate_col].value_counts(dropna=False))
        print("-" * 30)
    else:
        print("Hate label column not found.")

    # Additional Hate Analysis
    if hate_ann_col:
        print(f"{hate_ann_col} Distribution (Top 20):")
        print(df[hate_ann_col].value_counts(dropna=False).head(20))
        print("-" * 30)

    if protected_col:
        print(f"{protected_col} Distribution:")
        print(df[protected_col].value_counts(dropna=False))
        print("-" * 30)

    if attack_col:
        print(f"{attack_col} Distribution:")
        print(df[attack_col].value_counts(dropna=False))
        print("-" * 30)

    # Meme Category Analysis
    if meme_col:
        print(f"{meme_col} Distribution:")
        print(df[meme_col].value_counts(dropna=False))
        print("-" * 30)
    else:
        print("Meme label column not found.")

    # Meme Subcategory Analysis
    if subcat_col:
        print(f"{subcat_col} Distribution:")
        print(df[subcat_col].value_counts(dropna=False))
        print("-" * 30)

    # Check Missing
    print("Missing Values:")
    check_cols = [c for c in [img_col, text_col, hate_col, meme_col] if c]
    print(df[check_cols].isnull().sum())
    print("-" * 30)

    # Image Existence Check (Sample)
    base_dir = os.path.dirname(csv_path)
    print("Checking image existence for first 10 rows:")
    for idx, row in df.head(10).iterrows():
        img_rel_path = row[img_col] if img_col else None
        if pd.isna(img_rel_path):
            print(f"Row {idx}: Image Path is NaN")
            continue
            
        img_full_path = os.path.join(base_dir, img_rel_path)
        exists = os.path.exists(img_full_path)
        print(f"Row {idx}: {img_rel_path} -> Exists: {exists}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run EDA on the dataset.")
    parser.add_argument("--csv_path", type=str, default="data/dataset.csv", help="Path to metadata.csv")
    parser.add_argument("--output_path", type=str, default="results/eda_report.txt", help="Path to save report")
    
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    
    import sys
    original_stdout = sys.stdout
    with open(args.output_path, 'w', encoding='utf-8') as f:
        sys.stdout = f
        analyze_dataset(args.csv_path)
        sys.stdout = original_stdout
    
    print(f"Analysis saved to {args.output_path}")
