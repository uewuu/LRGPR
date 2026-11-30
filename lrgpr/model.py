"""The published LRGPR student with Soft OCEAN Coupling disabled."""

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import Tensor, nn

FEATURE_NAMES = ("dinov2_face", "wavlm", "roberta", "egemaps_lld")
FEATURE_WIDTHS = (384, 768, 1024, 25)
TOKEN_WIDTH = 96
HIDDEN_WIDTH = 384
TRAIT_COUNT = 5
MODALITY_COUNT = len(FEATURE_WIDTHS)
MODULATION_BOUND = 0.25


class _LightweightProjectionFusion(nn.Module):
    """Pool and project the four streams and build a global representation."""

    def __init__(self) -> None:
        super().__init__()
        self.modality_norms = nn.ModuleList(nn.LayerNorm(w) for w in FEATURE_WIDTHS)
        self.modality_projs = nn.ModuleList(
            nn.Sequential(nn.Linear(w, TOKEN_WIDTH), nn.GELU(), nn.Dropout(0.1))
            for w in FEATURE_WIDTHS
        )
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(MODALITY_COUNT * TOKEN_WIDTH),
            nn.Linear(MODALITY_COUNT * TOKEN_WIDTH, HIDDEN_WIDTH),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.LayerNorm(HIDDEN_WIDTH),
        )

    @staticmethod
    def _pool(features: Tensor, mask: Tensor | None) -> Tensor:
        if mask is None:
            return features.mean(dim=1)
        if mask.shape != features.shape[:2]:
            raise ValueError(
                f"Mask shape {tuple(mask.shape)} does not match the batch and time "
                f"dimensions of features with shape {tuple(features.shape)}."
            )
        mask = mask.bool().to(device=features.device)
        counts = mask.sum(dim=1, keepdim=True).clamp(min=1)
        values = features.masked_fill(~mask.unsqueeze(-1), 0.0)
        return values.sum(dim=1) / counts.to(dtype=features.dtype)

    def forward(
        self,
        features: Sequence[Tensor],
        masks: Sequence[Tensor | None] | None,
    ) -> tuple[Tensor, Tensor]:
        if len(features) != MODALITY_COUNT:
            raise ValueError("Expected four feature streams in model order.")
        if masks is not None and len(masks) != MODALITY_COUNT:
            raise ValueError("Expected one mask per feature stream.")

        projected = []
        for index, (feature, width) in enumerate(zip(features, FEATURE_WIDTHS)):
            if feature.ndim != 3 or feature.size(-1) != width:
                raise ValueError(
                    f"Expected stream {index} with shape (B, T, {width}). "
                    f"Found {tuple(feature.shape)}."
                )
            mask = masks[index] if masks is not None else None
            pooled = self._pool(feature, mask)
            normalized = self.modality_norms[index](pooled)
            projected.append(self.modality_projs[index](normalized))

        tokens = torch.stack(projected, dim=1)
        global_hidden = self.fusion_mlp(torch.cat(projected, dim=1))
        return global_hidden, tokens


class _ReliabilityGatedRefiner(nn.Module):
    """Refine modality values using Affect8 and trait-specific FiLM gates."""

    def __init__(self) -> None:
        super().__init__()
        self.affect_encoder = nn.Sequential(
            nn.Linear(8, 64), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(64, 64), nn.LayerNorm(64),
        )
        self.context_encoder = nn.Sequential(
            nn.Linear(MODALITY_COUNT * TOKEN_WIDTH, 128), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.LayerNorm(64),
        )
        self.trait_embeddings = nn.Parameter(torch.randn(TRAIT_COUNT, 16) * 0.02)
        self.joint_encoder = nn.Sequential(
            nn.Linear(208, 96), nn.GELU(), nn.Dropout(0.1), nn.Linear(96, 32),
        )
        self.modulation_heads = nn.ModuleList(
            nn.Linear(32, 2 * TOKEN_WIDTH) for _ in range(MODALITY_COUNT)
        )
        for head in self.modulation_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        self.reliability_head = nn.Sequential(
            nn.Linear(144, 32), nn.GELU(), nn.Dropout(0.0), nn.Linear(32, 1),
        )
        nn.init.zeros_(self.reliability_head[-1].weight)
        nn.init.constant_(self.reliability_head[-1].bias, math.log(0.9 / (1 - 0.9)))

    def forward(self, tokens: Tensor, affect8: Tensor) -> Tensor:
        batch_size = tokens.shape[0]
        if affect8.shape != (batch_size, 8):
            raise ValueError(
                f"Expected Affect8 with shape ({batch_size}, 8). "
                f"Found {tuple(affect8.shape)}."
            )
        affect = self.affect_encoder(affect8)
        context = self.context_encoder(tokens.reshape(batch_size, -1))
        agreement = affect * context
        traits = self.trait_embeddings.unsqueeze(0).expand(batch_size, -1, -1)

        affect_by_trait = affect.unsqueeze(1).expand(-1, TRAIT_COUNT, -1)
        context_by_trait = context.unsqueeze(1).expand(-1, TRAIT_COUNT, -1)
        agreement_by_trait = agreement.unsqueeze(1).expand(-1, TRAIT_COUNT, -1)
        joint = torch.cat(
            (affect_by_trait, context_by_trait, agreement_by_trait, traits), dim=-1
        )
        code = self.joint_encoder(joint)

        gamma_parts = []
        beta_parts = []
        for head in self.modulation_heads:
            gamma, beta = head(code).split(TOKEN_WIDTH, dim=-1)
            gamma_parts.append(MODULATION_BOUND * torch.tanh(gamma))
            beta_parts.append(MODULATION_BOUND * torch.tanh(beta))
        gamma = torch.stack(gamma_parts, dim=2)
        beta = torch.stack(beta_parts, dim=2)

        difference = (affect - context).abs().unsqueeze(1).expand(-1, TRAIT_COUNT, -1)
        reliability_features = torch.cat(
            (agreement_by_trait, difference, traits), dim=-1
        )
        logits = self.reliability_head(reliability_features).squeeze(-1)
        gate = torch.sigmoid(logits).unsqueeze(-1).unsqueeze(-1)

        base = tokens.unsqueeze(1)
        return base + gate * (base * gamma + beta)


class _IndependentTraitRouter(nn.Module):
    """Route from the original tokens and aggregate their refined values."""

    def __init__(self) -> None:
        super().__init__()
        self.trait_embeddings = nn.Parameter(
            torch.randn(TRAIT_COUNT, TOKEN_WIDTH) * 0.02
        )
        self.query_proj = nn.Linear(TOKEN_WIDTH, TOKEN_WIDTH)
        self.key_proj = nn.Linear(TOKEN_WIDTH, TOKEN_WIDTH)
        self.value_proj = nn.Linear(TOKEN_WIDTH, TOKEN_WIDTH)
        self.out_proj = nn.Linear(TOKEN_WIDTH, HIDDEN_WIDTH)
        self.attn_dropout = nn.Dropout(0.1)
        self.out_dropout = nn.Dropout(0.1)
        self.out_norm = nn.LayerNorm(HIDDEN_WIDTH)
        self.residual_alpha_logit = nn.Parameter(
            torch.tensor(math.log(0.2 / 0.8), dtype=torch.float32)
        )

    def forward(
        self, tokens: Tensor, refined_tokens: Tensor, global_hidden: Tensor
    ) -> Tensor:
        batch_size = tokens.shape[0]
        queries = self.query_proj(self.trait_embeddings).unsqueeze(0)
        queries = queries.expand(batch_size, -1, -1)
        keys = self.key_proj(tokens)
        logits = torch.matmul(queries, keys.transpose(1, 2)) / math.sqrt(TOKEN_WIDTH)
        routing = torch.softmax(logits, dim=-1)

        values = self.value_proj(refined_tokens)
        weights = self.attn_dropout(routing).unsqueeze(-1)
        context = torch.sum(weights * values, dim=2)

        delta = self.out_dropout(self.out_proj(context))
        alpha = torch.sigmoid(self.residual_alpha_logit.to(global_hidden))
        return self.out_norm(global_hidden.unsqueeze(1) + alpha * delta)


class _TraitRegressionHeads(nn.Module):
    """OCEAN residual scores, with an extra hidden layer for agreeableness."""

    def __init__(self) -> None:
        super().__init__()
        self.heads = nn.ModuleList()
        for trait_index in range(TRAIT_COUNT):
            layers = [nn.Linear(HIDDEN_WIDTH, 32), nn.ReLU(), nn.Dropout(0.1)]
            if trait_index == 3:
                layers.extend((nn.Linear(32, 32), nn.ReLU(), nn.Dropout(0.1)))
            self.heads.append(nn.Sequential(*layers, nn.Linear(32, 1)))

    def forward(self, hidden: Tensor) -> Tensor:
        return torch.cat(
            [head(hidden[:, index, :]) for index, head in enumerate(self.heads)], dim=1
        )


class LRGPR(nn.Module):
    """Inference model for the frozen four-stream LRGPR configuration."""

    def __init__(self) -> None:
        super().__init__()
        # Keep the names used in the Lightning checkpoints.
        self.concat_mlp_fusion = _LightweightProjectionFusion()
        self.rctmr_refiner = _ReliabilityGatedRefiner()
        self.rctmr_router = _IndependentTraitRouter()
        self.trait_heads = _TraitRegressionHeads()
        self.register_buffer("label_mean", torch.zeros(1, TRAIT_COUNT))
        self.trait_residual_scale = nn.Parameter(torch.ones(1, TRAIT_COUNT))

    def forward(
        self,
        features: Sequence[Tensor],
        masks: Sequence[Tensor | None] | None,
        affect8: Tensor,
    ) -> Tensor:
        """Return OCEAN predictions before the test-time clamp to [0, 1].

        Feature and mask order is DINOv2-face, WavLM, RoBERTa, eGeMAPS-LLD.
        """
        global_hidden, tokens = self.concat_mlp_fusion(features, masks)
        refined = self.rctmr_refiner(tokens, affect8.to(tokens))
        hidden = self.rctmr_router(tokens, refined, global_hidden)
        delta = self.trait_heads(hidden)
        return self.label_mean.to(delta) + self.trait_residual_scale.to(delta) * delta


def _check_checkpoint_config(checkpoint: Mapping) -> None:
    # Some settings affect inference without changing the state dict shapes.
    hyperparameters = checkpoint.get("hyper_parameters")
    if not isinstance(hyperparameters, Mapping):
        return
    config = hyperparameters.get("config")
    if not isinstance(config, Mapping):
        return

    expected = {
        "use_rctmr_soft_ocean_coupling": False,
        "table3_use_refinement": True,
        "use_residual_prediction": True,
        "trait_head_use_sigmoid": False,
        "taar_modulation_bound": MODULATION_BOUND,
    }
    mismatches = [
        name for name, value in expected.items() if config.get(name, value) != value
    ]
    features = config.get("feature_list", FEATURE_NAMES)
    if not isinstance(features, Sequence) or tuple(features) != FEATURE_NAMES:
        mismatches.append("feature_list")
    if mismatches:
        raise ValueError(
            "Checkpoint settings differ from the published LRGPR model in "
            + ", ".join(mismatches)
            + "."
        )


def load_lrgpr_checkpoint(path: str | Path) -> LRGPR:
    """Load inference weights from a state dict or a Lightning checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Expected a Lightning checkpoint or PyTorch state dict.")

    state_dict = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state_dict, Mapping):
        raise TypeError("The checkpoint's state_dict must be a mapping.")

    _check_checkpoint_config(checkpoint)
    weights = {
        name: value
        for name, value in state_dict.items()
        if name != "loss_log_vars" and not name.startswith("rctmr_soft_ocean_coupling.")
    }
    model = LRGPR()
    model.load_state_dict(weights, strict=True)
    return model.eval()
