"""Model architectures."""

from .convnext_eurosat import (
    create_convnext_eurosat,
    adapt_input_layer_to_13_channels,
    replace_classification_head,
    verify_model_forward_pass,
)

__all__ = [
    "create_convnext_eurosat",
    "adapt_input_layer_to_13_channels",
    "replace_classification_head",
    "verify_model_forward_pass",
]
