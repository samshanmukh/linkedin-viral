#Built by Pulse - Try it out at https://residualml.com

import argparse
import io
import json
import urllib.request
import math
import torch
from dataset import SimpleResizeTensor
from features import normalize_numeric_features, prediction_feature_values
from train import train_model, load_checkpoint


def _decode_count(log_value):
    return max(0.0, math.expm1(min(20.0, float(log_value))))


def predict_engagement(
    post_text,
    image_url="",
    followers=None,
    days_ago=None,
    metadata=None,
    image_data=None,
    train_if_needed=True,
):
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError("Prediction metadata must be a JSON object.")
    metadata = metadata or {}
    image_url = image_url or metadata.get("image_url", "")
    feature_values = prediction_feature_values(
        post_text,
        image_url=image_url,
        followers=followers,
        days_ago=days_ago,
        metadata=metadata,
    )
    numeric_values, numeric_mask = normalize_numeric_features(feature_values)
    numeric_tensor = torch.tensor([numeric_values], dtype=torch.float32)
    numeric_mask_tensor = torch.tensor([numeric_mask], dtype=torch.float32)

    model, tokenizer = load_checkpoint("checkpoint_pro.pt")
    if model is None:
        if not train_if_needed:
            raise RuntimeError(
                "No compatible model checkpoint found. Train the model with "
                "'python train.py' before using the web app."
            )
        print("No compatible model checkpoint found. Training a model...")
        model, tokenizer = train_model(epochs=50)
        
    model.eval()
    encoded = tokenizer.encode(post_text, max_len=model.max_len)
    X = torch.tensor([encoded], dtype=torch.long)
    
    from PIL import Image
    transform = SimpleResizeTensor(128)
    
    img_tensor = None
    if image_data is not None:
        if not isinstance(image_data, bytes):
            raise ValueError("Image data must be bytes.")
        from PIL import Image
        try:
            uploaded_image = Image.open(io.BytesIO(image_data))
        except (OSError, Image.DecompressionBombError) as error:
            raise ValueError("Uploaded image could not be decoded.") from error
        if uploaded_image.width * uploaded_image.height > 24_000_000:
            raise ValueError("Uploaded image dimensions are too large.")
        img = uploaded_image.convert("RGB")
        img_tensor = transform(img).unsqueeze(0)
    elif image_url:
        try:
            req = urllib.request.Request(image_url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=5) as response:
                image_data = response.read()
                img = Image.open(io.BytesIO(image_data)).convert("RGB")
                img_tensor = transform(img).unsqueeze(0)
        except Exception:
            img_tensor = None
            
    if img_tensor is None:
        img_tensor = torch.zeros((1, 3, 128, 128), dtype=torch.float32)
        
    with torch.no_grad():
        _, like_preds, comment_preds, _ = model(
            X,
            image_tensor=img_tensor,
            numeric_tensor=numeric_tensor,
            numeric_mask=numeric_mask_tensor,
        )
        
    return {
        "likes": _decode_count(like_preds[0].item()),
        "comments": _decode_count(comment_preds[0].item()),
    }


def predict_likes(post_text, image_url="", followers=None, days_ago=None, metadata=None):
    return predict_engagement(
        post_text,
        image_url=image_url,
        followers=followers,
        days_ago=days_ago,
        metadata=metadata,
    )["likes"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict LinkedIn post engagement.")
    parser.add_argument("post_content", nargs="*", help="Post text to analyze.")
    parser.add_argument("--image", default="", help="Post image URL.")
    parser.add_argument("--followers", type=float)
    parser.add_argument("--days_ago", "--days-ago", type=float)
    parser.add_argument(
        "--metadata",
        help="Path to a post JSON object with content, image URL, and numeric features.",
    )
    arguments = parser.parse_args()

    metadata = {}
    if arguments.metadata:
        with open(arguments.metadata, "r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        if not isinstance(metadata, dict):
            raise ValueError("--metadata must point to a JSON object.")

    post_content = " ".join(arguments.post_content) if arguments.post_content else ""
    image_url = arguments.image
    followers = arguments.followers
    days_ago = arguments.days_ago

    if not post_content and not arguments.metadata:
        print("--- LinkedIn Post Engagement Predictor ---")
        try:
            entered_content = input("Enter post text: ").strip()
            if entered_content:
                post_content = entered_content
            entered_image = input("Enter image URL (optional): ").strip()
            if entered_image:
                image_url = entered_image
            entered_followers = input("Enter follower count (optional): ").strip()
            if entered_followers:
                followers = float(entered_followers)
            entered_days = input("Enter days ago (optional): ").strip()
            if entered_days:
                days_ago = float(entered_days)
        except (KeyboardInterrupt, EOFError):
            print("\nCancelled.")
            exit(0)

    post_content = post_content or metadata.get("content") or (
        "Excited to announce our new Pro AI model launch! #AI #Tech"
    )
    image_url = image_url or metadata.get("image_url", "")
    predictions = predict_engagement(
        post_content,
        image_url=image_url,
        followers=followers,
        days_ago=days_ago,
        metadata=metadata,
    )
    print(f"\nPredicted Likes: {predictions['likes']:.1f}")
    print(f"Predicted Comments: {predictions['comments']:.1f}")
