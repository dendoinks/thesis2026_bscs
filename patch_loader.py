"""
patch_loader.py
Loads a .keras model saved with legacy Keras that used renorm/renorm_clipping/renorm_momentum
in BatchNormalization, which were removed in Keras 3 (TF 2.16+).

Usage:
    from patch_loader import load_model_patched
    model = load_model_patched("path/to/model.keras")
"""

import keras
from keras.src.layers.normalization.batch_normalization import BatchNormalization

# ── Patch BatchNormalization to swallow legacy renorm kwargs ──────────────────
_original_bn_init = BatchNormalization.__init__

def _patched_bn_init(self, *args, **kwargs):
    kwargs.pop("renorm", None)
    kwargs.pop("renorm_clipping", None)
    kwargs.pop("renorm_momentum", None)
    _original_bn_init(self, *args, **kwargs)

BatchNormalization.__init__ = _patched_bn_init

# ── Also patch from_config so deserialization path is covered ─────────────────
_original_bn_from_config = BatchNormalization.from_config.__func__

@classmethod
def _patched_bn_from_config(cls, config):
    config.pop("renorm", None)
    config.pop("renorm_clipping", None)
    config.pop("renorm_momentum", None)
    return _original_bn_from_config(cls, config)

BatchNormalization.from_config = _patched_bn_from_config

# ── Public helper ─────────────────────────────────────────────────────────────
def load_model_patched(path):
    return keras.models.load_model(path, safe_mode=False)