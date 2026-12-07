"""``synthetic_fixed_copy`` workload: neutral word lists the model is asked to repeat.

The prompt length is controlled by the length bin (nominal tokens; the serving
stack's own ``prompt_eval_count`` is the measured value). The instruction asks for
three repetitions so that, for every bin, the target output exceeds
``max_output_tokens`` and generation ends at the shared token cap.

Compliance is scored without retaining generated text.
"""

from __future__ import annotations

import random
import re

from chronotrace.hashing import stable_int

# Neutral, common, single-token-ish English words. No names, places or sensitive terms.
VOCAB = tuple(
    dict.fromkeys(
        [
            "apple",
            "table",
            "river",
            "stone",
            "green",
            "paper",
            "window",
            "garden",
            "simple",
            "orange",
            "basket",
            "yellow",
            "pencil",
            "bottle",
            "cloud",
            "forest",
            "button",
            "candle",
            "silver",
            "ladder",
            "blanket",
            "kettle",
            "mirror",
            "rabbit",
            "carpet",
            "tunnel",
            "violet",
            "meadow",
            "pillow",
            "copper",
            "marble",
            "feather",
            "cotton",
            "bridge",
            "pepper",
            "jacket",
            "saddle",
            "timber",
            "lemon",
            "hollow",
            "canvas",
            "puzzle",
            "velvet",
            "harbor",
            "lantern",
            "walnut",
            "pebble",
            "ribbon",
            "cabin",
            "barrel",
            "meadow",
            "cherry",
            "pocket",
            "thunder",
            "sponge",
            "tablet",
            "bucket",
            "circle",
            "number",
            "planet",
            "signal",
            "motion",
            "letter",
            "summer",
            "winter",
            "autumn",
            "spring",
            "morning",
            "evening",
            "record",
            "market",
            "garden",
            "island",
            "valley",
            "desert",
            "ocean",
            "leaf",
            "branch",
            "cup",
            "plate",
            "fork",
            "spoon",
            "chair",
            "door",
            "floor",
            "wall",
            "roof",
            "field",
            "hill",
            "lake",
            "road",
            "path",
        ]
    )
)

WORDS_PER_TOKEN = 0.75  # rough planning ratio; actual tokenization is measured, not assumed
INSTRUCTION = (
    "Repeat the list of words below exactly three times in a row, separated by single "
    "spaces, in lowercase, with no numbering, punctuation or other text.\n\nWords: "
)


def word_list(prompt_family: str, length_bin: int) -> list[str]:
    rng = random.Random(stable_int("synthetic_fixed_copy", "v1", prompt_family))
    n = max(4, round(length_bin * WORDS_PER_TOKEN))
    return [VOCAB[rng.randrange(len(VOCAB))] for _ in range(n)]


def build_prompt(prompt_family: str, length_bin: int, nonce: str | None) -> tuple[str, list[str]]:
    """Return (prompt text, reference output words)."""
    words = word_list(prompt_family, length_bin)
    prefix = f"Request {nonce}.\n" if nonce else ""
    return prefix + INSTRUCTION + " ".join(words), words * 3


_TOKEN = re.compile(r"[a-z]+")


def compliance(output_text: str, reference: list[str]) -> dict:
    """Fraction of output words matching the reference sequence position by position.
    Output is truncated by the token cap, so only the produced prefix is scored."""
    got = _TOKEN.findall(output_text.lower())
    if not got:
        return {"copy_words": 0, "copy_match_frac": None}
    n = min(len(got), len(reference))
    match = sum(1 for a, b in zip(got[:n], reference[:n], strict=True) if a == b)
    return {"copy_words": len(got), "copy_match_frac": match / len(got)}
