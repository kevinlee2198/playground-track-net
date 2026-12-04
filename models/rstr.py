import torch
import torch.nn as nn

PATCH_SIZE_FOR_FULL_ATTENTION = 16


class FactorizedAttentionLayer(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        num_frames: int,
        num_patches: int,
    ) -> None:
        super().__init__()
        self.num_frames = num_frames
        self.num_patches = num_patches

        self.norm_t = nn.LayerNorm(embed_dim)
        self.attn_t = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            batch_first=True,
        )

        self.norm_s = nn.LayerNorm(embed_dim)
        self.attn_s = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            batch_first=True,
        )

        self.norm_ff = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        T, S = self.num_frames, self.num_patches

        xt = x.view(B, T, S, D).permute(0, 2, 1, 3).reshape(B * S, T, D)
        xt_norm = self.norm_t(xt)
        xt_attn, _ = self.attn_t(xt_norm, xt_norm, xt_norm)
        xt = xt + xt_attn
        x = xt.reshape(B, S, T, D).permute(0, 2, 1, 3).reshape(B, N, D)

        xs = x.view(B, T, S, D).reshape(B * T, S, D)
        xs_norm = self.norm_s(xs)
        xs_attn, _ = self.attn_s(xs_norm, xs_norm, xs_norm)
        xs = xs + xs_attn
        x = xs.reshape(B, N, D)

        x = x + self.ff(self.norm_ff(x))

        return x


class TSATTHead(nn.Module):
    def __init__(
        self,
        patch_size: int = PATCH_SIZE_FOR_FULL_ATTENTION,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        ff_dim: int = 256,
        num_frames: int = 3,
        img_h: int = 288,
        img_w: int = 512,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.img_h = img_h
        self.img_w = img_w
        self.grid_h = img_h // patch_size
        self.grid_w = img_w // patch_size
        self.num_patches = self.grid_h * self.grid_w
        self.patch_dim = patch_size * patch_size

        self.patch_proj = nn.Linear(self.patch_dim, embed_dim)

        self.pos_spatial = nn.Parameter(
            torch.randn(1, self.num_patches, embed_dim) * 0.02
        )
        self.pos_temporal = nn.Parameter(torch.randn(1, num_frames, embed_dim) * 0.02)

        self.layers = nn.ModuleList(
            [
                FactorizedAttentionLayer(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    ff_dim=ff_dim,
                    num_frames=num_frames,
                    num_patches=self.num_patches,
                )
                for _ in range(num_layers)
            ]
        )

        self.output_proj = nn.Linear(embed_dim, self.patch_dim)
        self._zero_init_output()

    def _zero_init_output(self) -> None:
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def _patchify(self, frame: torch.Tensor) -> torch.Tensor:
        B = frame.shape[0]
        p = self.patch_size
        patches = frame.reshape(B, 1, self.grid_h, p, self.grid_w, p)
        patches = patches.permute(0, 2, 4, 3, 5, 1).reshape(
            B, self.num_patches, self.patch_dim
        )
        return patches

    def _unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        B = tokens.shape[0]
        p = self.patch_size
        tokens = tokens.reshape(B, self.grid_h, self.grid_w, p, p)
        frame = tokens.permute(0, 1, 3, 2, 4).reshape(B, 1, self.img_h, self.img_w)
        return frame

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        T = self.num_frames
        S = self.num_patches

        all_patches = self._patchify(x.reshape(B * T, 1, self.img_h, self.img_w))
        all_patches = all_patches.reshape(B, T, S, self.patch_dim)

        tokens = self.patch_proj(all_patches)
        tokens = tokens + self.pos_spatial.unsqueeze(1)
        tokens = tokens + self.pos_temporal.unsqueeze(2)

        tokens = tokens.reshape(B, T * S, -1)
        for layer in self.layers:
            tokens = layer(tokens)

        tokens = self.output_proj(tokens)
        tokens = tokens.reshape(B * T, S, self.patch_dim)
        delta = self._unpatchify(tokens)
        return delta.reshape(B, T, self.img_h, self.img_w)


class RSTRHead(nn.Module):
    """Residual-Driven Spatio-Temporal Refinement head.

    Fuses raw logits with MDD attention maps, applies stochastic masking
    during training, predicts a residual delta via TSATTHead, and returns
    sigmoid(draft + delta).

    Args:
        logit_channels: Number of draft logit channels (3 for 3 frames).
        attention_channels: Number of MDD attention channels (4: 2 prev + 2 next).
        dropout_p: Dropout probability for stochastic masking (training only).
        **tsatt_kwargs: Forwarded to TSATTHead constructor.
    """

    def __init__(
        self,
        logit_channels: int = 3,
        attention_channels: int = 4,
        dropout_p: float = 0.1,
        **tsatt_kwargs,
    ) -> None:
        super().__init__()
        self.fusion_conv = nn.Conv2d(
            logit_channels + attention_channels,
            logit_channels,
            kernel_size=1,
            bias=True,
        )
        self.dropout = nn.Dropout(p=dropout_p)
        self.tsatt = TSATTHead(num_frames=logit_channels, **tsatt_kwargs)
        self.sigmoid = nn.Sigmoid()

        nn.init.kaiming_uniform_(self.fusion_conv.weight, nonlinearity="relu")
        if self.fusion_conv.bias is not None:
            nn.init.zeros_(self.fusion_conv.bias)

    def forward(
        self,
        logits: torch.Tensor,
        attention: torch.Tensor | None,
        return_logits: bool = False,
    ) -> torch.Tensor:
        """Refine draft logits using MDD attention and Transformer residual.

        Args:
            logits: (B, 3, H, W) raw heatmap logits from backbone (pre-sigmoid).
            attention: (B, 4, H, W) MDD attention maps. Must not be None.
            return_logits: If True, skip the final sigmoid and return the
                refined logits.

        Returns:
            heatmaps: (B, 3, H, W) refined heatmaps in [0, 1], or refined
                logits if ``return_logits`` is True.

        Raises:
            ValueError: If attention is None.
        """
        if attention is None:
            raise ValueError(
                "RSTRHead requires MDD attention maps but received "
                "attention=None. The R-STR pipeline depends on MDD "
                "attention for logit fusion."
            )

        fused = torch.cat([logits, attention], dim=1)
        unmasked_draft = self.fusion_conv(fused)

        masked_draft = self.dropout(unmasked_draft)

        delta = self.tsatt(masked_draft)

        refined = unmasked_draft + delta
        return refined if return_logits else self.sigmoid(refined)
