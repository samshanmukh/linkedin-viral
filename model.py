#Built by Pulse - Try it out at https://residualml.com

import torch
import torch.nn as nn
import torch.nn.functional as F
from image_encoder import ProCNNImageEncoder
from features import NUMERIC_FEATURES

class LinkedInProTransformerModel(nn.Module):
    def __init__(self, vocab_size=10000, d_model=256, n_heads=8, d_ff=1024, n_layers=4, max_len=256):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.n_layers = n_layers
        self.max_len = max_len
        self.numeric_feature_count = len(NUMERIC_FEATURES)
        
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_len, d_model)
        
        # Pro-grade CNN Image Encoder
        self.cnn_encoder = ProCNNImageEncoder(d_model=d_model)
        
        self.numeric_projection = nn.Sequential(
            nn.Linear(self.numeric_feature_count * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        
        self.fusion_projection = nn.Linear(d_model * 3, d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            batch_first=True,
            activation='gelu',
            norm_first=True,
            dropout=0.1
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        self.ln_final = nn.LayerNorm(d_model)
        
        # Language model head (classification over vocabulary)
        self.lm_head = nn.Linear(d_model, vocab_size)
        
        # Robust regression / classification head for predicting likes
        self.reg_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1)
        )
        self.comments_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model // 2, 1)
        )

    def forward(
        self,
        idx,
        image_tensor=None,
        numeric_tensor=None,
        numeric_mask=None,
        targets=None,
        like_targets=None,
        like_mask=None,
        comment_targets=None,
        comment_mask=None,
    ):
        N, T = idx.shape
        device = idx.device
        
        positions = torch.arange(0, T, dtype=torch.long, device=device).unsqueeze(0).expand(N, T)
        
        tok_emb = self.token_embedding(idx) # (N, T, d_model)
        pos_emb = self.pos_embedding(positions) # (N, T, d_model)
        x = tok_emb + pos_emb
        
        # Prepare image features (if None, use zeros)
        if image_tensor is not None:
            img_feats = self.cnn_encoder(image_tensor) # (N, d_model)
        else:
            img_feats = torch.zeros((N, self.d_model), device=device)

        if numeric_tensor is None:
            numeric_tensor = torch.zeros(
                (N, self.numeric_feature_count), device=device, dtype=tok_emb.dtype
            )
            if numeric_mask is None:
                numeric_mask = torch.zeros_like(numeric_tensor)
        elif numeric_tensor.shape != (N, self.numeric_feature_count):
            raise ValueError(
                f"numeric_tensor must have shape (batch, {self.numeric_feature_count})."
            )
        if numeric_mask is None:
            numeric_mask = torch.ones_like(numeric_tensor)
        elif numeric_mask.shape != (N, self.numeric_feature_count):
            raise ValueError(
                f"numeric_mask must have shape (batch, {self.numeric_feature_count})."
            )
        numeric_feats = self.numeric_projection(
            torch.cat([numeric_tensor, numeric_mask.to(numeric_tensor.dtype)], dim=-1)
        )

        img_feats_expanded = img_feats.unsqueeze(1).expand(-1, T, -1) # (N, T, d_model)
        numeric_feats_expanded = numeric_feats.unsqueeze(1).expand(-1, T, -1)
        
        combined = torch.cat([x, img_feats_expanded, numeric_feats_expanded], dim=-1)
        x = self.fusion_projection(combined) # (N, T, d_model)
            
        # Causal mask for autoregressive LM (let PyTorch handle causal mask via is_causal=True or pass boolean mask)
        # passing nn.Transformer.generate_square_subsequent_mask can cause float('-inf') warnings if redundant with is_causal=True
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=device).to(torch.bool) if T > 1 else None
        
        x = self.transformer_encoder(x, mask=mask, is_causal=True)
        x = self.ln_final(x)
        
        # LM logits
        lm_logits = self.lm_head(x) # (N, T, vocab_size)
        
        # Pooled representation for likes prediction (mean pooling over sequence)
        pooled = x.mean(dim=1) # (N, d_model)
        like_preds = self.reg_head(pooled).squeeze(-1) # (N,), in log1p(likes) space
        comment_preds = self.comments_head(pooled).squeeze(-1) # (N,), in log1p(comments) space
        
        loss = lm_logits.new_zeros(())
        
        if targets is not None:
            lm_loss = F.cross_entropy(lm_logits.reshape(-1, self.vocab_size), targets.reshape(-1), ignore_index=0)
            loss = loss + lm_loss
                
        if like_targets is not None:
            if like_mask is None:
                loss = loss + 0.1 * F.mse_loss(like_preds, like_targets)
            else:
                observed_likes = like_mask.bool()
                if observed_likes.any():
                    loss = loss + 0.1 * F.mse_loss(
                        like_preds[observed_likes],
                        like_targets[observed_likes],
                    )

        if comment_targets is not None:
            if comment_mask is None:
                loss = loss + 0.1 * F.mse_loss(comment_preds, comment_targets)
            else:
                observed_comments = comment_mask.bool()
                if observed_comments.any():
                    loss = loss + 0.1 * F.mse_loss(
                        comment_preds[observed_comments],
                        comment_targets[observed_comments],
                    )
            
        return lm_logits, like_preds, comment_preds, loss
