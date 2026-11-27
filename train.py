#Built by Pulse - Try it out at https://residualml.com

import os
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tokenizer import Tokenizer
from dataset import get_dataloader
from model import LinkedInProTransformerModel
from features import FEATURE_VERSION, NUMERIC_FEATURES

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def _project_path(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_DIR, path)


def save_checkpoint(model, tokenizer, optimizer, epoch, filepath="checkpoint_pro.pt"):
    filepath = _project_path(filepath)
    state = {
        "vocab_size": model.vocab_size,
        "d_model": model.d_model,
        "n_heads": model.n_heads,
        "d_ff": model.d_ff,
        "n_layers": model.n_layers,
        "max_len": model.max_len,
        "feature_version": FEATURE_VERSION,
        "numeric_features": list(NUMERIC_FEATURES),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch
    }
    torch.save(state, filepath)
    tokenizer.save(os.path.join(PROJECT_DIR, "tokenizer.json"))

def load_checkpoint(filepath="checkpoint_pro.pt"):
    tokenizer = Tokenizer()
    tokenizer_path = os.path.join(PROJECT_DIR, "tokenizer.json")
    if os.path.exists(tokenizer_path):
        tokenizer.load(tokenizer_path)
        
    filepath = _project_path(filepath)
    if not os.path.exists(filepath):
        return None, tokenizer
        
    state = torch.load(filepath, map_location="cpu")
    if (
        state.get("feature_version") != FEATURE_VERSION
        or state.get("numeric_features") != list(NUMERIC_FEATURES)
    ):
        print(
            "Checkpoint uses an older feature schema; retrain it to use the "
            "numeric missing-value masks."
        )
        return None, tokenizer

    model_state = state["model_state"]
    n_layers = state.get("n_layers")
    if n_layers is None:
        layer_indices = [
            int(key.split(".")[2])
            for key in model_state
            if key.startswith("transformer_encoder.layers.")
        ]
        if not layer_indices:
            raise ValueError(f"No transformer layers found in checkpoint: {filepath}")
        n_layers = max(layer_indices) + 1
    d_ff = state.get("d_ff")
    if d_ff is None:
        d_ff = model_state["transformer_encoder.layers.0.linear1.weight"].shape[0]
    model = LinkedInProTransformerModel(
        vocab_size=state["vocab_size"],
        d_model=state["d_model"],
        n_heads=state.get("n_heads", 16),
        d_ff=d_ff,
        n_layers=n_layers,
        max_len=state["max_len"],
    )
    model.load_state_dict(state["model_state"])
    return model, tokenizer

def train_model(epochs=50, batch_size=4, lr=3e-4):
    loader, tokenizer = get_dataloader(
        json_path=os.path.join(PROJECT_DIR, "posts.json"),
        batch_size=batch_size,
        max_len=128,
    )
    vocab_size = len(tokenizer.word2idx) + 10
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = LinkedInProTransformerModel(
        vocab_size=vocab_size,
        d_model=256,
        n_heads=8,
        d_ff=1024,
        n_layers=4,
        max_len=128
    ).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    
    # Add a SequentialLR / LinearLR warmup for 3 epochs followed by CosineAnnealingLR for stability
    warmup_epochs = 3
    warmup_scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=1e-5)
    scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs])
    
    print(f"Starting Pro-grade PyTorch training for {epochs} epochs on {device} (with {warmup_epochs} warmup epochs)...")
    
    model.train()
    for epoch in range(epochs):
        for (
            X_batch,
            img_batch,
            numeric_batch,
            numeric_mask_batch,
            likes_batch,
            likes_mask,
            comments_batch,
            comments_mask,
        ) in loader:
            X_batch = X_batch.to(device)
            img_batch = img_batch.to(device)
            numeric_batch = numeric_batch.to(device)
            numeric_mask_batch = numeric_mask_batch.to(device)
            likes_batch = likes_batch.to(device)
            likes_mask = likes_mask.to(device)
            comments_batch = comments_batch.to(device)
            comments_mask = comments_mask.to(device)

            if X_batch.size(1) > 1:
                lm_inputs = X_batch[:, :-1]
                lm_targets = X_batch[:, 1:]
            else:
                lm_inputs = X_batch
                lm_targets = X_batch
                
            optimizer.zero_grad()
            _, _, _, loss = model(
                lm_inputs,
                image_tensor=img_batch,
                numeric_tensor=numeric_batch,
                numeric_mask=numeric_mask_batch,
                targets=lm_targets,
                like_targets=likes_batch,
                like_mask=likes_mask,
                comment_targets=comments_batch,
                comment_mask=comments_mask,
            )
            loss.backward()
            
            # Gradient clipping (tighter max_norm=0.5 for stable early training)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            
            optimizer.step()
            
        scheduler.step()
        print(f"Epoch {epoch+1}/{epochs} - Step Loss: {loss.item():.4f} - LR: {scheduler.get_last_lr()[0]:.6f}")
        if (epoch + 1) % 5 == 0 or (epoch + 1) == epochs:
            save_checkpoint(
                model, tokenizer, optimizer, epoch + 1, os.path.join(PROJECT_DIR, "checkpoint_pro.pt")
            )
    print("Pro-grade PyTorch training complete and checkpoint saved.")
    return model, tokenizer

if __name__ == "__main__":
    train_model(epochs=50)
