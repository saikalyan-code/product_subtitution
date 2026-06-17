"""Product substitute prediction — load data, train, score, evaluate."""

from substitute.config import load_config
from substitute.constants import FEATURE_NAMES, FEATURE_VERSION
from substitute.data.cache import prepare_data, prepare_split_pairs
from substitute.data.loaders import load_catalog, load_search, norm_product_id
from substitute.data.prep import build_l3_activity
from substitute.eval.evaluate import load_model, run_evaluate
from substitute.features.pairs import (
    compute_confidence,
    feature_matrix,
    features_to_array,
    pair_features,
)
from substitute.models.train import train
from substitute.scoring.score import score_pair
from substitute.synthetic import generate_synthetic_data

# Backward-compatible aliases (notebooks / scripts)
_norm_product_id = norm_product_id
_feature_matrix = feature_matrix

__all__ = [
    "FEATURE_NAMES",
    "FEATURE_VERSION",
    "build_l3_activity",
    "compute_confidence",
    "feature_matrix",
    "features_to_array",
    "generate_synthetic_data",
    "load_catalog",
    "load_config",
    "load_model",
    "load_search",
    "norm_product_id",
    "pair_features",
    "prepare_data",
    "prepare_split_pairs",
    "run_evaluate",
    "score_pair",
    "train",
    "_feature_matrix",
    "_norm_product_id",
]
