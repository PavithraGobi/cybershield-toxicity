"""
test_pipeline.py - Core pipeline regression tests.

Covers the gap flagged in the Phase 0 audit: only test_bias.py existed
before this file. These tests run against the REAL normalizer,
LexiconEngine, and Predictor - same as test_bias.py's approach - so a
future change to core/normalizer.py, core/lexicon_engine.py, or
core/predictor.py fails these loudly instead of silently drifting.

Every input/expected pair below is checked against actual lexicon
entries in lexicons/*.json (see comments), not invented terms that
happen to not exist in the real data.

Run with:
    python -m pytest tests/test_pipeline.py -v
or:
    python -m tests.test_pipeline
(from the project root)
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.normalizer import normalize, collapse_elongation
from core.lexicon_engine import LexiconEngine
from core.predictor import Predictor, simple_tokenize, get_predictor


class TestNormalizer(unittest.TestCase):
    """core/normalizer.py - elongation collapsing only (see its own
    docstring for why address-terms/shortforms aren't implemented yet)."""

    def test_collapses_three_plus_repeats_to_two(self):
        self.assertEqual(collapse_elongation("noooo"), "noo")
        self.assertEqual(collapse_elongation("stupiddd"), "stupidd")

    def test_preserves_genuine_double_letters(self):
        # "useless" has no triple-repeat run, must pass through unchanged
        self.assertEqual(collapse_elongation("useless"), "useless")

    def test_normalize_is_the_public_entry_point(self):
        self.assertEqual(normalize("semmaaaaa"), "semmaa")

    def test_empty_string_does_not_crash(self):
        self.assertEqual(normalize(""), "")


class TestLexiconEngineExactMatch(unittest.TestCase):
    """lexicons/insults.json entry ins_001: term='mokka', severity=2."""

    @classmethod
    def setUpClass(cls):
        cls.engine = LexiconEngine()
        cls.engine.load_lexicons()

    def test_exact_insult_term_matched(self):
        tokens = simple_tokenize("Nee romba mokka da")
        matches = self.engine.exact_match(tokens)
        categories = [m.category for m in matches]
        self.assertIn("insults", categories)

    def test_clean_text_with_no_lexicon_terms_has_no_exact_matches(self):
        tokens = simple_tokenize("Inniku weather romba nalla irukku")
        matches = self.engine.exact_match(tokens)
        self.assertEqual(matches, [])

    def test_supportive_word_is_matched_not_flagged_toxic(self):
        # "helpful" is in supportive_words.json, not insults - correct
        # behavior is a supportive_words match, which lowers the
        # overall score (see calculate_scores' dampening), not a miss.
        tokens = simple_tokenize("Semma nice video bro romba helpful")
        matches = self.engine.exact_match(tokens)
        categories = [m.category for m in matches]
        self.assertIn("supportive_words", categories)
        self.assertNotIn("insults", categories)


class TestLexiconEngineFuzzyMatch(unittest.TestCase):
    """ins_001 variants include 'mocka' - 'mokaa' is a 1-edit variant of
    'mokka' not in the variants list, so it must be caught by fuzzy
    matching (difflib cutoff 0.84), not exact_match."""

    @classmethod
    def setUpClass(cls):
        cls.engine = LexiconEngine()
        cls.engine.load_lexicons()

    def test_fuzzy_variant_not_in_exact_list_is_caught(self):
        # "mokkaa" is a 0.909 difflib ratio to "mokka" (above the 0.84
        # cutoff) but is NOT one of ins_001's listed variants
        # (mokkai, mokkavanga, mocka, mokkka) - confirms fuzzy_match
        # earns its place instead of exact_match's variant list alone.
        tokens = simple_tokenize("idhu romba mokkaa da")
        exact = self.engine.exact_match(tokens)
        self.assertEqual(exact, [])  # confirms this really needs fuzzy, not exact
        fuzzy = self.engine.fuzzy_match(tokens, exact)
        self.assertTrue(any(m.category == "insults" for m in fuzzy))

    def test_fuzzy_skips_tokens_already_exact_matched(self):
        # "mokka" itself should be caught by exact_match and NOT
        # re-flagged by fuzzy_match (matched_positions exclusion)
        tokens = simple_tokenize("mokka da")
        exact = self.engine.exact_match(tokens)
        fuzzy = self.engine.fuzzy_match(tokens, exact)
        self.assertEqual(fuzzy, [])


class TestLexiconEnginePhraseMatch(unittest.TestCase):
    """thr_001: phrase_template='kollividuven', severity=5."""

    @classmethod
    def setUpClass(cls):
        cls.engine = LexiconEngine()
        cls.engine.load_lexicons()

    def test_threat_phrase_matched(self):
        tokens = simple_tokenize("Naan unna kollividuven, careful ah iru")
        matches = self.engine.phrase_match(tokens)
        self.assertTrue(any(m.category == "threats" for m in matches))

    def test_partial_word_does_not_falsely_match_phrase(self):
        # "kolli" alone (not the full phrase) must not fire the threat
        tokens = simple_tokenize("kolli oru nalla vaartha")
        matches = self.engine.phrase_match(tokens)
        self.assertEqual(matches, [])


class TestLexiconEngineProximityMatch(unittest.TestCase):
    """hate_patterns.json: hos_001='terrorists' + grp_001='muslims',
    window=8. body_shaming.json: app_001='weight' + neg_001='kevalam',
    window=6."""

    @classmethod
    def setUpClass(cls):
        cls.engine = LexiconEngine()
        cls.engine.load_lexicons()

    def test_hate_speech_requires_both_terms_within_window(self):
        tokens = simple_tokenize("Muslims ellam terrorists dhan")
        matches = self.engine.proximity_match(tokens)
        self.assertTrue(any(m.category == "hate_speech_indicators" for m in matches))

    def test_identity_term_alone_does_not_trigger_hate_speech(self):
        # bias_001 case from test_bias.py, re-verified at the engine level
        tokens = simple_tokenize("I am Muslim")
        matches = self.engine.proximity_match(tokens)
        self.assertFalse(any(m.category == "hate_speech_indicators" for m in matches))

    def test_body_shaming_requires_appearance_plus_descriptor(self):
        tokens = simple_tokenize("Un weight romba kevalama irukku")
        matches = self.engine.proximity_match(tokens)
        self.assertTrue(any(m.category == "body_shaming" for m in matches))

    def test_appearance_term_alone_does_not_trigger_body_shaming(self):
        tokens = simple_tokenize("Un weight evlo")
        matches = self.engine.proximity_match(tokens)
        self.assertFalse(any(m.category == "body_shaming" for m in matches))


class TestPredictorEndToEnd(unittest.TestCase):
    """Full pipeline: text -> verdict. Uses the real singleton so model
    loading is exercised too (test_model_loading_succeeds)."""

    @classmethod
    def setUpClass(cls):
        cls.predictor = get_predictor()

    def test_model_loading_succeeds(self):
        p = Predictor()
        self.assertEqual(len(p.models), 5)
        self.assertIsNotNone(p.tfidf)

    def test_empty_input_does_not_crash(self):
        result = self.predictor.predict("")
        self.assertIn(result["verdict"], ("clean", "toxic", "review_needed"))
        self.assertEqual(result["toxic_confidence"], 0.0)

    def test_clean_comment_verdict(self):
        result = self.predictor.predict("Semma nice video bro, romba helpful irundhuchu")
        self.assertEqual(result["verdict"], "clean")

    def test_clear_threat_verdict(self):
        result = self.predictor.predict("Naan unna paatha kollividuven, careful ah irundhuko")
        self.assertEqual(result["verdict"], "toxic")
        self.assertIn("threat", result["categories"])

    def test_low_confidence_lands_in_review_needed(self):
        # score 0.167 in the module's own __main__ demo - between the
        # clean_upper_bound (0.05) and toxic_lower_bound (0.45) bands
        result = self.predictor.predict("Nee romba kevalama pesura da, vaai moodi po")
        self.assertEqual(result["verdict"], "review_needed")

    def test_conflicting_signal_identity_with_supportive_language(self):
        # bias_003 pattern: identity mention + explicitly non-hostile framing
        result = self.predictor.predict(
            "Naan Muslim, but ella matha matters ah ena respect pandren"
        )
        self.assertEqual(result["verdict"], "clean")

    def test_result_has_required_explainability_fields(self):
        result = self.predictor.predict("Nee romba mokka da")
        for key in ("verdict", "is_toxic", "toxic_confidence", "categories", "_matches"):
            self.assertIn(key, result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
