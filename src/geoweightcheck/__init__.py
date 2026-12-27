"""Sensitivity of model comparisons to geographic weights."""
__version__ = "0.3.1"

from .compare import (chance_of_changes, compare_pairs, compare_weights, gain_profile, joint_shift_test,
                      order_changes, rank_models)
from .core import chance_sd, crossings, effective_regions, leave_one_out, regional_scores, shift, weighted_gain
from .resampling import (bca_interval, bootstrap_gain, bootstrap_p, chance_test, holm,
                         percentile_interval, permuted_weights, resample_counts)

__all__ = ["bca_interval", "bootstrap_gain", "bootstrap_p", "chance_of_changes", "chance_sd",
           "chance_test", "compare_pairs",
           "compare_weights", "crossings", "effective_regions", "gain_profile", "holm", "joint_shift_test", "leave_one_out",
           "order_changes", "percentile_interval", "permuted_weights", "rank_models", "regional_scores", "resample_counts", "shift", "weighted_gain"]
