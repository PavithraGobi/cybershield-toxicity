"""
Tanglish text normalization layer (v3 spec item 6, build-order step 1).

Scope of this file right now: ONLY character-elongation collapsing
(spec section 6.2's regex). The address-term dict ("dei"/"dey"/"da") and
shortform expansion ("u" -> "you") described in the spec are deliberately
NOT implemented here yet - this file should grow into those once 6.2 is
verified (per spec 6.3: measure recall/false-positive impact before
adding more normalization rules on top), not all at once.

Why this exists at all (see lexicon_engine.py + the spec's 6.1):
LexiconEngine.fuzzy_match() only catches spelling variants for the
"insults" and "supportive_words" categories, only single tokens >= 3
chars, only at a 0.84 difflib similarity cutoff, and never for
phrase-based categories (threats, harassment, hate_speech, body_shaming).
Elongated spellings ("noooo", "stupiddd", "ahhhh") are exactly the kind
of variant that's cheap to catch with one regex BEFORE tokenization,
instead of relying on every such variant having been hand-typed into a
lexicon entry's "variants" list.

Call normalize() on raw text, before tokenization - see
core/predictor.py's simple_tokenize() and
core/module13_annotation.py's simple_tokenize() (currently two
near-duplicate copies of the same lower+strip+split logic). Wiring this
in means calling normalize(text) as the first line of both, so live
inference and the training-data labeling pipeline normalize the same
way and never silently drift apart.
"""

import re

# Collapse any character repeated 3+ times in a row down to 2 repeats.
# Examples:
#   "noooo"     -> "noo"
#   "ahhhh"     -> "ahh"
#   "stupiddd"  -> "stupidd"
#   "semmaaaaa" -> "semmaa"
#
# Capped at 2 (not 1) on purpose: collapsing all the way to 1 repeat
# would turn "ssss" inside a word that's *supposed* to have a double
# letter (e.g. English "stupid" has no double letter, but plenty of
# Tanglish/English tokens do - "useless", "thrash", "watch") into a
# different, possibly unmatched token. Capping at 2 still normalizes
# the elongation signal while leaving genuinely-doubled letters intact,
# since a real double letter only ever has exactly 2 in a row to begin
# with - this regex only fires on 3+ in a row.
_ELONGATION_PATTERN = re.compile(r"(.)\1{2,}")


def collapse_elongation(text: str) -> str:
    """Collapse runs of 3+ identical characters down to 2.

    Operates on whatever case/text is passed in - call this on already-
    lowercased text if that's what the rest of the pipeline expects
    (predictor.py's simple_tokenize lowercases first), or on raw text
    if you want elongation collapsed before any other processing. The
    regex itself is case-sensitive-agnostic in effect (it matches any
    repeated character, whatever case it's in), so order relative to
    .lower() doesn't change the result.
    """
    return _ELONGATION_PATTERN.sub(r"\1\1", text)


def normalize(text: str) -> str:
    """Single entry point for this module. Currently just elongation
    collapsing (see module docstring for why the other planned steps -
    address-term canonicalization, shortform expansion - aren't here
    yet). Kept as a named function (not inlined at call sites) so
    predictor.py and module13_annotation.py can both call
    `normalize(text)` and get the same behavior without duplicating
    logic, and so later normalization steps can be added here in one
    place instead of two.
    """
    return collapse_elongation(text)


if __name__ == "__main__":
    samples = [
        "noooo stop it",
        "ahhhh you are so stupiddd",
        "semmaaaaa nice video bro",
        "Nee romba kevalamaaaa pesura da",
        "useless thrash watch",  # genuine double letters - should NOT shrink further
        "kollividuvennnn",
    ]
    for s in samples:
        print(f"{s!r:45} -> {normalize(s)!r}")
