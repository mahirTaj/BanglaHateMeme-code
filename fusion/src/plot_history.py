import pandas as pd
import matplotlib.pyplot as plt
import os
import argparse

def plot_history_from_csv(csv_path, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    epochs = df['epoch']

    # 1. Loss Curve
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, df['train_loss'], label='Train Loss', marker='o', color='red')
    if 'val_loss' in df.columns:
        plt.plot(epochs, df['val_loss'], label='Val Loss', marker='o', color='blue')
    plt.title('Loss over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'loss_curve.png'))
    plt.close()

    # 2. Hate Metrics
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, df['hate_f1'], label='Hate F1 (Macro)', marker='s', color='blue')
    plt.plot(epochs, df['hate_acc'], label='Hate Accuracy', marker='^', color='green')
    plt.plot(epochs, df['hate_precision'], label='Hate Precision', marker='x', color='cyan')
    plt.title('Hate Classification Metrics over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'hate_history.png'))
    plt.close()

    # 3. Meme Metrics
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, df['meme_f1'], label='Meme F1 (Macro)', marker='s', color='purple')
    plt.plot(epochs, df['meme_acc'], label='Meme Accuracy', marker='^', color='orange')
    plt.plot(epochs, df['meme_precision'], label='Meme Precision', marker='x', color='brown')
    plt.title('Meme Classification Metrics over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'meme_history.png'))
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", type=str, default="checkpoints/history.csv")
    parser.add_argument("--results_dir", type=str, default="results")
    
    args = parser.parse_args()
    
    print(f"Loading history from {args.csv_path}...")
    if os.path.exists(args.csv_path):
        plot_history_from_csv(args.csv_path, args.results_dir)
        print(f"Plots saved to {args.results_dir}")
    else:
        print(f"ERROR: {args.csv_path} not found.")
