import json
import io
import urllib.request
import math
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tokenizer import Tokenizer
from features import normalize_numeric_features

class SimpleResizeTensor:
    def __init__(self, size):
        self.size = size
    def __call__(self, img):
        img = img.resize((self.size, self.size), Image.BILINEAR)
        import numpy as np
        arr = np.array(img, dtype=np.float32) / 255.0
        if len(arr.shape) == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        arr = arr.transpose(2, 0, 1)
        tensor = torch.from_numpy(arr)
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        return (tensor - mean) / std

class LinkedInDataset(Dataset):
    def __init__(self, json_path="posts.json", tokenizer=None, max_len=64, img_size=128):
        self.json_path = json_path
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.posts = []
        self.records = []
        self.image_urls = []
        self.likes = []
        self.likes_available = []
        self.comments = []
        self.comments_available = []
        self.image_cache = {}
        self.transform = SimpleResizeTensor(img_size)
        self.load_data()

    def load_data(self):
        try:
            with open(self.json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            posts_raw = data.get("posts", [])
            for item in posts_raw:
                content = item.get("content", "")
                img_url = item.get("image_url", "")
                likes_value = item.get("likes")
                comments_value = item.get("comments")
                likes = float(likes_value) if likes_value is not None else 0.0
                comments = float(comments_value) if comments_value is not None else 0.0
                self.records.append(item)
                self.posts.append(content)
                self.image_urls.append(img_url)
                self.likes.append(likes)
                self.likes_available.append(float(likes_value is not None))
                self.comments.append(comments)
                self.comments_available.append(float(comments_value is not None))
        except FileNotFoundError:
            self.records = [
                {"content": "Hello world", "followers": 500, "days_ago": 2, "likes": 0},
                {"content": "Second post", "followers": 15000, "days_ago": 5, "likes": 12},
            ]
            self.posts = [record["content"] for record in self.records]
            self.image_urls = ["", ""]
            self.likes = [0.0, 12.0]
            self.likes_available = [1.0, 1.0]
            self.comments = [0.0, 0.0]
            self.comments_available = [0.0, 0.0]

    def __len__(self):
        return len(self.posts)

    def __getitem__(self, idx):
        post = self.posts[idx]
        img_url = self.image_urls[idx]
        record = self.records[idx]
        likes = math.log1p(max(0.0, self.likes[idx]))
        comments = math.log1p(max(0.0, self.comments[idx]))
        likes_available = torch.tensor(self.likes_available[idx], dtype=torch.bool)
        comments_available = torch.tensor(
            self.comments_available[idx], dtype=torch.bool
        )
        
        encoded = self.tokenizer.encode(post, max_len=self.max_len)
        x = torch.tensor(encoded, dtype=torch.long)
        numeric_values, numeric_mask = normalize_numeric_features(record)
        numeric_tensor = torch.tensor(numeric_values, dtype=torch.float32)
        numeric_mask_tensor = torch.tensor(numeric_mask, dtype=torch.float32)
        
        img_tensor = None
        if img_url:
            if img_url not in self.image_cache:
                try:
                    req = urllib.request.Request(
                        img_url,
                        headers={'User-Agent': 'Mozilla/5.0'}
                    )
                    with urllib.request.urlopen(req, timeout=5) as response:
                        image_data = response.read()
                        img = Image.open(io.BytesIO(image_data)).convert("RGB")
                        self.image_cache[img_url] = self.transform(img)
                except Exception:
                    self.image_cache[img_url] = None
            img_tensor = self.image_cache[img_url]
                
        if img_tensor is None:
            img_tensor = torch.zeros(
                (3, self.transform.size, self.transform.size), dtype=torch.float32
            )
            
        like_target = torch.tensor(likes, dtype=torch.float32)
        comment_target = torch.tensor(comments, dtype=torch.float32)
        return (
            x,
            img_tensor,
            numeric_tensor,
            numeric_mask_tensor,
            like_target,
            likes_available,
            comment_target,
            comments_available,
        )

def get_dataloader(json_path="posts.json", batch_size=2, max_len=128, shuffle=True):
    tokenizer = Tokenizer(vocab_size=1000)
    dataset = LinkedInDataset(json_path, tokenizer=None, max_len=max_len)
    tokenizer.build_vocab(dataset.posts)
    dataset.tokenizer = tokenizer
    
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return loader, tokenizer
