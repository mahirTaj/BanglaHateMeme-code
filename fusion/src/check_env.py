import sys
import os
import argparse
import pandas as pd

def check_environment(dataset_path):
    print(f"--- Environment Check ---")
    print(f"Python Executable: {sys.executable}")
    print(f"CWD: {os.getcwd()}")
    print("-" * 30)

    # 1. Check Libraries
    try:
        import transformers
        print(f"Transformers version: {transformers.__version__}")
    except ImportError as e:
        print(f"Error importing transformers: {e}")

    try:
        import torch
        print(f"Torch version: {torch.__version__}")
        print(f"CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU Device: {torch.cuda.get_device_name(0)}")
    except ImportError as e:
        print(f"Error importing torch: {e}")
    
    print("-" * 30)

    # 2. Check Dataset Paths
    print(f"Checking Dataset Path: {dataset_path}")
    if os.path.exists(dataset_path):
        print(f"[SUCCESS] Dataset directory exists.")
        
        # Check metadata
        csv_path = os.path.join(dataset_path, "metadata.csv")
        if os.path.exists(csv_path):
            print(f"[SUCCESS] metadata.csv found.")
            try:
                df = pd.read_csv(csv_path)
                print(f"Metadata loaded. Total rows: {len(df)}")
                
                # Check images folder
                img_path = os.path.join(dataset_path, "images")
                if os.path.exists(img_path):
                    print(f"[SUCCESS] Images folder found.")
                    # Check first image
                    if 'Image Path' in df.columns:
                        first_img = df['Image Path'].iloc[0]
                        full_first_path = os.path.join(dataset_path, first_img)
                        print(f"Verifying first image: {full_first_path}")
                        print(f"Exists: {os.path.exists(full_first_path)}")
                else:
                    print(f"[WARNING] Images folder NOT found at {img_path}")
            except Exception as e:
                print(f"[ERROR] Reading metadata: {e}")
        else:
            print(f"[ERROR] metadata.csv NOT found at {csv_path}")
    else:
        print(f"[ERROR] Dataset path does NOT exist: {dataset_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check environment and dataset paths.")
    parser.add_argument("--dataset_path", type=str, 
                        default="data",
                        help="Path to the dataset directory")
    parser.add_argument("--output_path", type=str, default=None,
                        help="Path to save the check results (optional)")
    
    args = parser.parse_args()
    
    if args.output_path:
        os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
        import sys
        original_stdout = sys.stdout
        with open(args.output_path, 'w', encoding='utf-8') as f:
            sys.stdout = f
            check_environment(args.dataset_path)
            sys.stdout = original_stdout
        print(f"Environment check saved to {args.output_path}")
    else:
        check_environment(args.dataset_path)
