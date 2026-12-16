import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


# ---------------------------------------------------------------------------
# Backbone loaders
# ---------------------------------------------------------------------------
def build_text_encoder(name):
    """Load any HF text encoder (BanglaBERT/ELECTRA, XLM-R, MuRIL, IndicBERT...)."""
    model = AutoModel.from_pretrained(name)
    return model, model.config.hidden_size


def build_image_encoder(name):
    """Load a vision encoder. CLIP/SigLIP need their vision-tower classes; the
    rest (ViT, BEiT, DeiT, Swin) load through AutoModel."""
    lname = name.lower()
    if "clip" in lname:
        from transformers import CLIPVisionModel
        model = CLIPVisionModel.from_pretrained(name)
    elif "siglip" in lname:
        from transformers import SiglipVisionModel
        model = SiglipVisionModel.from_pretrained(name)
    else:
        model = AutoModel.from_pretrained(name)
    return model, model.config.hidden_size


def _masked_mean(x, mask):
    """Mean-pool x (B, L, D) over valid positions given mask (B, L) of 1/0."""
    mask = mask.unsqueeze(-1).float()
    return (x * mask).sum(1) / mask.sum(1).clamp(min=1e-6)


def _n_heads(dim):
    for h in (8, 4, 2, 1):
        if dim % h == 0:
            return h
    return 1


# ---------------------------------------------------------------------------
# Fusion modules. Each takes projected sequences/pooled vectors in a common
# dim D and returns a fused vector; `out_dim` tells the classifier its width.
# ---------------------------------------------------------------------------
class ConcatFusion(nn.Module):
    """Baseline: concatenate the two pooled embeddings."""
    def __init__(self, dim):
        super().__init__()
        self.out_dim = 2 * dim

    def forward(self, T, t_mask, t_pool, V, v_pool):
        return torch.cat([t_pool, v_pool], dim=1)


class GatedFusion(nn.Module):
    """Gated Multimodal Unit (Arevalo et al., 2017)."""
    def __init__(self, dim):
        super().__init__()
        self.wt = nn.Linear(dim, dim)
        self.wv = nn.Linear(dim, dim)
        self.wz = nn.Linear(2 * dim, dim)
        self.out_dim = dim

    def forward(self, T, t_mask, t_pool, V, v_pool):
        ht = torch.tanh(self.wt(t_pool))
        hv = torch.tanh(self.wv(v_pool))
        z = torch.sigmoid(self.wz(torch.cat([t_pool, v_pool], dim=1)))
        return z * ht + (1 - z) * hv


class BilinearFusion(nn.Module):
    """Low-rank bilinear (Hadamard) fusion — captures multiplicative interaction."""
    def __init__(self, dim):
        super().__init__()
        self.wt = nn.Linear(dim, dim)
        self.wv = nn.Linear(dim, dim)
        self.out_dim = dim

    def forward(self, T, t_mask, t_pool, V, v_pool):
        return self.wt(t_pool) * self.wv(v_pool)


class CrossAttentionFusion(nn.Module):
    """Text-guided image attention: the text CLS/mean queries the image tokens.
    Fused = [text ; image-context-attended-by-text]."""
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, _n_heads(dim), batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.out_dim = 2 * dim

    def forward(self, T, t_mask, t_pool, V, v_pool):
        q = t_pool.unsqueeze(1)                     # (B, 1, D)
        ctx, _ = self.attn(q, V, V)                 # attend over image tokens
        ctx = self.norm(ctx.squeeze(1))
        return torch.cat([t_pool, ctx], dim=1)


class CoAttentionFusion(nn.Module):
    """Symmetric co-attention (ViLBERT/LXMERT style): text attends to image and
    image attends to text; both enriched representations are fused."""
    def __init__(self, dim):
        super().__init__()
        self.t2v = nn.MultiheadAttention(dim, _n_heads(dim), batch_first=True)
        self.v2t = nn.MultiheadAttention(dim, _n_heads(dim), batch_first=True)
        self.norm_t = nn.LayerNorm(dim)
        self.norm_v = nn.LayerNorm(dim)
        self.out_dim = 2 * dim

    def forward(self, T, t_mask, t_pool, V, v_pool):
        key_pad = (t_mask == 0)                      # True = ignore (padding)
        tv, _ = self.t2v(T, V, V)                    # text enriched by image
        vt, _ = self.v2t(V, T, T, key_padding_mask=key_pad)  # image enriched by text
        a = self.norm_t(_masked_mean(tv, t_mask))
        b = self.norm_v(vt.mean(dim=1))
        return torch.cat([a, b], dim=1)


FUSION_REGISTRY = {
    "concat": ConcatFusion,
    "gated": GatedFusion,
    "bilinear": BilinearFusion,
    "cross_attention": CrossAttentionFusion,
    "co_attention": CoAttentionFusion,
}


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------
class FusionModel(nn.Module):
    def __init__(self,
                 text_model="csebuetnlp/banglabert",
                 image_model="google/vit-base-patch16-224",
                 fusion="concat",
                 proj_dim=768,
                 num_hate_classes=2,
                 num_meme_classes=2,
                 dropout=0.3):
        super().__init__()
        if fusion not in FUSION_REGISTRY:
            raise ValueError(f"Unknown fusion '{fusion}'. Options: {list(FUSION_REGISTRY)}")

        self.text_encoder, text_hidden = build_text_encoder(text_model)
        self.image_encoder, image_hidden = build_image_encoder(image_model)

        # Project both modalities into a common space so any backbone pair works.
        self.text_proj = nn.Linear(text_hidden, proj_dim)
        self.image_proj = nn.Linear(image_hidden, proj_dim)

        self.fusion = FUSION_REGISTRY[fusion](proj_dim)
        fused_dim = self.fusion.out_dim

        self.dropout = nn.Dropout(0.5)

        def head(n_out):
            return nn.Sequential(
                nn.Linear(fused_dim, 256),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, n_out),
            )

        self.hate_head = head(num_hate_classes)
        self.meme_head = head(num_meme_classes)

    def _encode_text(self, input_ids, attention_mask):
        out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = out.last_hidden_state                 # (B, L, H)
        T = self.text_proj(seq)                     # (B, L, D)
        t_pool = _masked_mean(T, attention_mask)
        return T, attention_mask, t_pool

    def _encode_image(self, pixel_values):
        out = self.image_encoder(pixel_values=pixel_values)
        seq = out.last_hidden_state
        if seq.dim() == 4:                          # conv backbones: (B, C, H, W)
            seq = seq.flatten(2).transpose(1, 2)    # -> (B, HW, C)
        V = self.image_proj(seq)                    # (B, L, D)
        v_pool = V.mean(dim=1)
        return V, v_pool

    def forward(self, input_ids, attention_mask, pixel_values):
        T, t_mask, t_pool = self._encode_text(input_ids, attention_mask)
        V, v_pool = self._encode_image(pixel_values)

        fused = self.fusion(T, t_mask, t_pool, V, v_pool)
        fused = self.dropout(fused)

        return self.hate_head(fused), self.meme_head(fused)
