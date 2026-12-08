"""Early-exit stopping rules applied to saved per-exit outputs (numpy only).

A rule looks at the class probabilities from every exit and marks the exits
where each image may stop. Each image stops at the first marked exit from
MIN_EXIT onward; an image that is never marked stops at the last exit. Exits are
numbered from 1. Because rules only use exits up to where they stop, applying
them to saved outputs gives the same answer as running the network sequentially.
"""

import numpy as np

from exit_outputs import ExitOutputs, macro_f1

MIN_EXIT = 2  # every adaptive rule may stop from exit 2 onward (plan, section 1.2)


def first_stop(may_stop: np.ndarray, min_exit: int = MIN_EXIT) -> np.ndarray:
    """Exit number (1-based) where each image stops, from a [images, exits] boolean array."""
    may_stop = np.array(may_stop, dtype=bool)
    if may_stop.ndim != 2 or not 1 <= min_exit <= may_stop.shape[1]:
        raise ValueError("may_stop must be [images, exits] and min_exit a valid exit number")
    may_stop[:, :min_exit - 1] = False
    may_stop[:, -1] = True
    return may_stop.argmax(axis=1) + 1


def fixed_exit(num_images: int, exit_number: int) -> np.ndarray:
    """Every image uses the same exit."""
    return np.full(num_images, exit_number, dtype=np.int64)


def confidence_exits(probabilities: np.ndarray, threshold: float, min_exit: int = MIN_EXIT) -> np.ndarray:
    """Confidence only (Kaya et al.): stop once the top class probability reaches the threshold."""
    return first_stop(probabilities.max(axis=-1) >= threshold, min_exit)


def unchanged_transitions(probabilities: np.ndarray) -> np.ndarray:
    """For each image and exit, how many transitions in a row the predicted class has stayed the same.

    0 at exit 1 and wherever the class differs from the previous exit's; it grows
    by 1 at each exit that repeats the previous exit's class.
    """
    predicted = probabilities.argmax(axis=-1)
    runs = np.zeros(predicted.shape, dtype=np.int64)
    for k in range(1, predicted.shape[1]):
        runs[:, k] = np.where(predicted[:, k] == predicted[:, k - 1], runs[:, k - 1] + 1, 0)
    return runs


def patience_exits(probabilities: np.ndarray, patience: int, min_exit: int = MIN_EXIT) -> np.ndarray:
    """Patience (Zhou et al.): stop once the class has been unchanged for `patience` transitions.

    That is, patience + 1 consecutive exits agree, so patience p stops no earlier
    than exit p + 1.
    """
    if patience < 1:
        raise ValueError("patience must be at least 1")
    return first_stop(unchanged_transitions(probabilities) >= patience, min_exit)


def confidence_agreement_exits(probabilities: np.ndarray, threshold: float,
                               min_exit: int = MIN_EXIT) -> np.ndarray:
    """Confidence + agreement: top probability >= threshold and the class equals the previous exit's."""
    return first_stop((probabilities.max(axis=-1) >= threshold)
                      & (unchanged_transitions(probabilities) >= 1), min_exit)


def largest_probability_change(probabilities: np.ndarray) -> np.ndarray:
    """Largest change in any class probability since the previous exit, [images, exits].

    Exit 1 has no previous exit, so its entry is infinite (never stable).
    """
    change = np.full(probabilities.shape[:2], np.inf)
    change[:, 1:] = np.abs(np.diff(probabilities, axis=1)).max(axis=-1)
    return change


def confidence_stability_exits(probabilities: np.ndarray, threshold: float, max_change: float,
                               min_exit: int = MIN_EXIT) -> np.ndarray:
    """Confidence + stability: top probability >= threshold and no class probability
    moved more than max_change since the previous exit.

    Probabilities lie in [0, 1], so max_change = 1 never blocks a stop and the rule
    becomes confidence only (from exit 2 onward).
    """
    if max_change < 0:
        raise ValueError("max_change cannot be negative")
    return first_stop((probabilities.max(axis=-1) >= threshold)
                      & (largest_probability_change(probabilities) <= max_change), min_exit)


def beem_scores(probabilities: np.ndarray, weights) -> np.ndarray:
    """BEEM's accumulated score S at every exit, [images, exits] (Bajpai & Hanawal, eq. 2).

    S_i = S_(i-1) + w_i * C_i while the predicted class equals the previous exit's,
    and S_i = w_i * C_i when it changes (and at exit 1). C_i is the top class
    probability at exit i and w_i the exit's weight.
    """
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (probabilities.shape[1],) or (weights < 0).any():
        raise ValueError("need one non-negative weight per exit")
    weighted = probabilities.max(axis=-1) * weights[None, :]
    predicted = probabilities.argmax(axis=-1)
    scores = np.empty(weighted.shape)
    scores[:, 0] = weighted[:, 0]
    for k in range(1, weighted.shape[1]):
        same = predicted[:, k] == predicted[:, k - 1]
        scores[:, k] = np.where(same, scores[:, k - 1], 0.0) + weighted[:, k]
    return scores


def beem_exits(probabilities: np.ndarray, weights, alpha: float, min_exit: int = MIN_EXIT) -> np.ndarray:
    """BEEM: stop once the accumulated score reaches alpha (one alpha shared by every exit).

    Exit 1 adds to the score but, like every rule here, cannot stop the image.
    """
    return first_stop(beem_scores(probabilities, weights) >= alpha, min_exit)


def never_stop(num_images: int, num_exits: int) -> np.ndarray:
    """Never stop early: every image runs to the last exit."""
    return first_stop(np.zeros((num_images, num_exits), dtype=bool))


def predictions_at(probabilities: np.ndarray, exits: np.ndarray) -> np.ndarray:
    """The class each image's chosen exit predicts."""
    return probabilities[np.arange(len(exits)), exits - 1].argmax(axis=-1)


def score(outputs: ExitOutputs, exits: np.ndarray, probabilities: np.ndarray | None = None,
          all_heads: bool = True, extra_multiply_adds=None) -> dict:
    """Macro-F1, accuracy and average compute (share of the full model) for chosen exits.

    all_heads=True charges for every head up to the stop, as an adaptive rule
    needs; use all_heads=False for a fixed exit used on its own.
    extra_multiply_adds, one count per exit, charges for extra work a rule does
    at every exit it checks (such as a confidence corrector); it is added on top
    of the network, so a rule that never stops early can cost more than 1.0.
    """
    probabilities = outputs.probabilities() if probabilities is None else probabilities
    predicted = predictions_at(probabilities, exits)
    profile = outputs.compute_profile()
    compute = profile.mean_fraction(exits, all_heads=all_heads)
    if extra_multiply_adds is not None:
        extra = np.asarray(extra_multiply_adds, dtype=np.int64)
        if extra.shape != (outputs.num_exits,) or (extra < 0).any():
            raise ValueError("extra_multiply_adds needs one non-negative count per exit")
        compute += float(np.cumsum(extra)[np.asarray(exits) - 1].mean()) / profile.full
    return {
        "macro_f1": macro_f1(outputs.labels, predicted, outputs.num_classes),
        "accuracy": float((predicted == outputs.labels).mean()),
        "compute": compute,
        "exit_counts": np.bincount(exits, minlength=outputs.num_exits + 1)[1:].tolist(),
    }
