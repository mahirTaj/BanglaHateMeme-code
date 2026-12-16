import torch
from torch.utils.data import Dataset
import pandas as pd
import os
from PIL import Image
from transformers import AutoTokenizer, AutoImageProcessor
from torchvision import transforms

class ThesisDataset(Dataset):
    def __init__(self, csv_path, img_dir, max_len=128, text_model="csebuetnlp/banglabert", image_model="google/vit-base-patch16-224", transform=None):
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.max_len = max_len
        self.transform = transform

        # Initialize Tokenizer and Image Processor.
        # AutoImageProcessor adapts to whatever vision backbone is chosen
        # (ViT / BEiT / DeiT / Swin / CLIP / SigLIP).
        self.tokenizer = AutoTokenizer.from_pretrained(text_model)
        self.image_processor = AutoImageProcessor.from_pretrained(image_model)
        
        # Resolve column names so this works across dataset versions.
        # Old dataset uses 'Final_Hate_Label'/'Meme_Meme_Category';
        # the released dataset uses 'Hate Label'/'Meme Label'.
        self.img_col = self._pick_column(['Image Path', 'image_path'])
        self.text_col = self._pick_column(['OCR Text', 'ocr_text'])
        hate_col = self._pick_column(['Final_Hate_Label', 'Hate Label', 'hate_label'])
        meme_col = self._pick_column(['Meme_Meme_Category', 'Meme Label', 'meme_label'])

        # Filter out rows where image doesn't exist to avoid runtime errors
        self.df['full_img_path'] = self.df[self.img_col].apply(lambda x: os.path.join(self.img_dir, str(x)) if pd.notna(x) else None)
        # We might want to keep all rows and just use a dummy image if missing, but better to filter for clean training
        # User constraint: "model should not fail".
        # But if image is missing, we can't extract features. Let's check existence.
        # For efficiency, we assume metadata is mostly correct or we deal with it in __getitem__.

        # Process Labels
        # Hate: 'hate' -> 1, 'non-hate' -> 0
        self.df['hate_label_enc'] = self.df[hate_col].apply(lambda x: 1 if x == 'hate' else 0)

        # Meme: 'meme' -> 1, others -> 0 (binary as requested)
        self.df['meme_label_enc'] = self.df[meme_col].apply(lambda x: 1 if x == 'meme' else 0)

    def _pick_column(self, candidates):
        """Return the first candidate column name that exists in the dataframe."""
        for name in candidates:
            if name in self.df.columns:
                return name
        raise KeyError(
            f"None of the expected columns {candidates} found in CSV. "
            f"Available columns: {list(self.df.columns)}"
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # 1. Text Processing
        text = str(row[self.text_col])
        if pd.isna(text) or text == 'nan':
            text = ""
            
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        
        # 2. Image Processing
        img_path = row['full_img_path']
        image = None
        if img_path and os.path.exists(img_path):
            try:
                image = Image.open(img_path).convert('RGB')
                if self.transform:
                    image = self.transform(image)
            except:
                # If image is corrupt, use black image
                image = Image.new('RGB', (224, 224), color='black')
        else:
            # If path is missing, use black image
            image = Image.new('RGB', (224, 224), color='black')
            
        img_features = self.image_processor(image, return_tensors="pt")
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'pixel_values': img_features['pixel_values'].flatten(0, 1), # (3, 224, 224)
            'hate_label': torch.tensor(row['hate_label_enc'], dtype=torch.long),
            'meme_label': torch.tensor(row['meme_label_enc'], dtype=torch.long)
        }

    def get_labels(self):
        return {
            'hate': self.df['hate_label_enc'].values,
            'meme': self.df['meme_label_enc'].values
        }
