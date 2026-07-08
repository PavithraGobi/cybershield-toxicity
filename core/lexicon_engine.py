"""
LexiconEngine - rule-based detection engine for Tamil-English
cyberbullying lexicons.

Implements the design from the architecture phase:
load_lexicons -> exact_match -> fuzzy_match -> phrase_match ->
proximity_match -> calculate_scores -> generate_features
"""

import json
import os
import difflib
from dataclasses import dataclass, field


LEXICON_DIR = os.path.join(os.path.dirname(__file__), "..", "lexicons")

FUZZY_THRESHOLD = 0.84  # similarity ratio (0-1) for fuzzy variant matching


@dataclass
class Match:
    category: str
    term: str
    severity: float
    positions: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)


class LexiconEngine:
    def __init__(self, lexicon_dir: str = LEXICON_DIR):
        self.lexicon_dir = lexicon_dir
        self.lexicons = {}
        self._exact_lookup = {}   # category -> {term: (severity/weight, canonical)}
        self._phrase_lookup = {}  # category -> list of (phrase_tokens, severity, meta)

    # ── load_lexicons ────────────────────────────────────────
    def load_lexicons(self):
        """Read all 7 lexicon JSON files and build fast lookup structures."""
        files = {
            "insults": "insults.json",
            "threats": "threats.json",
            "hate_patterns": "hate_patterns.json",
            "body_shaming": "body_shaming.json",
            "harassment": "harassment.json",
            "supportive_words": "supportive_words.json",
            "identity_terms": "identity_terms.json",
        }

        for category, filename in files.items():
            path = os.path.join(self.lexicon_dir, filename)
            if not os.path.exists(path):
                raise FileNotFoundError(f"Required lexicon file missing: {path}")
            with open(path, "r", encoding="utf-8") as f:
                self.lexicons[category] = json.load(f)

        self._build_indexes()
        return self.lexicons

    def _build_indexes(self):
        # Single-token categories: insults, supportive_words
        for category in ["insults", "supportive_words"]:
            data = self.lexicons[category]
            lookup = {}
            for entry in data["entries"]:
                weight_key = "severity" if "severity" in entry else "boost_weight"
                weight = entry[weight_key]
                terms = [entry["term"]] + entry.get("variants", [])
                for t in terms:
                    lookup[t.lower()] = (weight, entry.get("canonical_root", entry["term"]))
            self._exact_lookup[category] = lookup

        # identity_terms (single-token, no severity, just presence)
        identity_lookup = {}
        for entry in self.lexicons["identity_terms"]["entries"]:
            terms = [entry["term"]] + entry.get("variants", [])
            for t in terms:
                identity_lookup[t.lower()] = (entry["identity_type"], entry["term"])
        self._exact_lookup["identity_terms"] = identity_lookup

        # Phrase categories: threats, harassment
        for category in ["threats", "harassment"]:
            data = self.lexicons[category]
            phrases = []
            for entry in data["entries"]:
                all_phrases = [entry["phrase_template"]] + entry.get("variants", [])
                for p in all_phrases:
                    phrases.append({
                        "tokens": p.lower().split(),
                        "severity": entry["severity"],
                        "id": entry["id"],
                        "sub_type": entry.get("sub_type"),
                    })
            self._phrase_lookup[category] = phrases

        # Hate patterns: two paired lists
        hp = self.lexicons["hate_patterns"]
        self._hostility_lookup = {}
        for entry in hp["hostility_terms"]:
            for t in [entry["term"]] + entry.get("variants", []):
                self._hostility_lookup[t.lower()] = entry["severity"]
        self._group_ref_lookup = {}
        for entry in hp["group_reference_terms"]:
            for t in [entry["term"]] + entry.get("variants", []):
                self._group_ref_lookup[t.lower()] = entry["term"]
        self._hate_window = hp.get("co_occurrence_window_tokens", 8)

        # Body shaming: two paired lists
        bs = self.lexicons["body_shaming"]
        self._appearance_lookup = {}
        for entry in bs["appearance_terms"]:
            for t in [entry["term"]] + entry.get("variants", []):
                self._appearance_lookup[t.lower()] = entry["trait_type"]
        self._negative_descriptor_lookup = {}
        for entry in bs["negative_descriptor_terms"]:
            for t in [entry["term"]] + entry.get("variants", []):
                self._negative_descriptor_lookup[t.lower()] = entry["severity"]
        self._body_window = bs.get("co_occurrence_window_tokens", 6)

    # ── exact_match ───────────────────────────────────────────
    def exact_match(self, tokens: list) -> list:
        """Single-token exact lookups: insults, supportive_words, identity_terms."""
        matches = []
        for idx, tok in enumerate(tokens):
            tok_l = tok.lower()

            if tok_l in self._exact_lookup.get("insults", {}):
                weight, canon = self._exact_lookup["insults"][tok_l]
                matches.append(Match("insults", canon, weight, [idx]))

            if tok_l in self._exact_lookup.get("supportive_words", {}):
                weight, canon = self._exact_lookup["supportive_words"][tok_l]
                matches.append(Match("supportive_words", canon, weight, [idx]))

            if tok_l in self._exact_lookup.get("identity_terms", {}):
                id_type, canon = self._exact_lookup["identity_terms"][tok_l]
                matches.append(Match("identity_terms", canon, 0, [idx], {"identity_type": id_type}))

        return matches

    # ── fuzzy_match ───────────────────────────────────────────
    def fuzzy_match(self, tokens: list, exact_matches: list) -> list:
        """Catch spelling variants for insults/supportive_words that exact_match missed."""
        matched_positions = {m.positions[0] for m in exact_matches if m.positions}
        matches = []

        for category in ["insults", "supportive_words"]:
            vocab = list(self._exact_lookup.get(category, {}).keys())
            for idx, tok in enumerate(tokens):
                if idx in matched_positions:
                    continue
                tok_l = tok.lower()
                if len(tok_l) < 3:
                    continue
                best = difflib.get_close_matches(tok_l, vocab, n=1, cutoff=FUZZY_THRESHOLD)
                if best:
                    weight, canon = self._exact_lookup[category][best[0]]
                    matches.append(Match(category, canon, weight, [idx], {"fuzzy": True, "matched_to": best[0]}))

        return matches

    # ── phrase_match ──────────────────────────────────────────
    def phrase_match(self, tokens: list) -> list:
        """N-gram window matching for threats and harassment phrase templates."""
        matches = []
        tokens_l = [t.lower() for t in tokens]

        for category in ["threats", "harassment"]:
            for phrase_entry in self._phrase_lookup[category]:
                ptoks = phrase_entry["tokens"]
                plen = len(ptoks)
                if plen == 0 or plen > len(tokens_l):
                    continue
                for start in range(len(tokens_l) - plen + 1):
                    window = tokens_l[start:start + plen]
                    if window == ptoks:
                        matches.append(Match(
                            category,
                            " ".join(ptoks),
                            phrase_entry["severity"],
                            list(range(start, start + plen)),
                            {"phrase_id": phrase_entry["id"], "sub_type": phrase_entry.get("sub_type")}
                        ))

        return matches

    # ── proximity_match ───────────────────────────────────────
    @staticmethod
    def _scan_terms(tokens_l: list, lookup: dict, max_phrase_len: int = 3) -> list:
        """Find occurrences of lookup keys (which may be multi-word) in
        the token stream. Returns list of (start_idx, end_idx, matched_key)."""
        hits = []
        n = len(tokens_l)
        for start in range(n):
            for plen in range(min(max_phrase_len, n - start), 0, -1):
                candidate = " ".join(tokens_l[start:start + plen])
                if candidate in lookup:
                    hits.append((start, start + plen - 1, candidate))
                    break  # longest match at this position wins
        return hits

    def proximity_match(self, tokens: list) -> list:
        """Co-occurrence matching for hate_speech_indicators and body_shaming.
        Handles multi-word terms (e.g. 'skin colour') via n-gram scanning,
        not just single-token lookup."""
        matches = []
        tokens_l = [t.lower() for t in tokens]

        # Hate speech: hostility term + group reference term within window
        hostility_hits = self._scan_terms(tokens_l, self._hostility_lookup)
        group_hits = self._scan_terms(tokens_l, self._group_ref_lookup)

        for h_start, h_end, h_term in hostility_hits:
            for g_start, g_end, g_term in group_hits:
                distance = min(abs(h_start - g_end), abs(g_start - h_end))
                if distance <= self._hate_window:
                    severity = self._hostility_lookup[h_term]
                    matches.append(Match(
                        "hate_speech_indicators",
                        f"{g_term}+{h_term}",
                        severity,
                        [g_start, h_start],
                        {"hostility_term": h_term, "group_term": g_term}
                    ))

        # Body shaming: appearance term + negative descriptor within window
        appearance_hits = self._scan_terms(tokens_l, self._appearance_lookup)
        descriptor_hits = self._scan_terms(tokens_l, self._negative_descriptor_lookup)

        for a_start, a_end, a_term in appearance_hits:
            for d_start, d_end, d_term in descriptor_hits:
                distance = min(abs(a_start - d_end), abs(d_start - a_end))
                if distance <= self._body_window:
                    severity = self._negative_descriptor_lookup[d_term]
                    matches.append(Match(
                        "body_shaming",
                        f"{a_term}+{d_term}",
                        severity,
                        [a_start, d_start],
                        {"appearance_term": a_term, "descriptor_term": d_term}
                    ))

        return matches

    # ── calculate_scores ──────────────────────────────────────
    def calculate_scores(self, all_matches: list) -> dict:
        """Aggregate raw matches into per-category + overall scores."""
        category_raw = {
            "insults": 0.0, "threats": 0.0, "hate_speech_indicators": 0.0,
            "body_shaming": 0.0, "harassment": 0.0, "supportive_words": 0.0,
        }
        max_severity = 0
        identity_count = 0

        for m in all_matches:
            if m.category == "identity_terms":
                identity_count += 1
                continue
            if m.category in category_raw:
                category_raw[m.category] += m.severity
                if m.severity > max_severity:
                    max_severity = m.severity

        def normalize(x, cap=10.0):
            return min(x / cap, 1.0)

        scores = {
            "insult_score": normalize(category_raw["insults"]),
            "threat_score": normalize(category_raw["threats"]),
            "hate_score": normalize(category_raw["hate_speech_indicators"]),
            "body_score": normalize(category_raw["body_shaming"]),
            "harassment_score": normalize(category_raw["harassment"]),
            "supportive_score": normalize(category_raw["supportive_words"], cap=2.0),
            "identity_count": identity_count,
            "max_severity": max_severity,
        }

        raw_total = (category_raw["insults"] + category_raw["threats"]
                     + category_raw["hate_speech_indicators"] + category_raw["body_shaming"]
                     + category_raw["harassment"])
        dampened = max(0.0, raw_total - category_raw["supportive_words"] * 1.5)
        scores["overall_score"] = normalize(dampened, cap=12.0)

        return scores

    # ── generate_features ────────────────────────────────────
    def generate_features(self, tokens: list) -> dict:
        """Full pipeline: run all match stages, then build the final
        flat feature dict consumed by the ML feature fusion layer."""
        exact = self.exact_match(tokens)
        fuzzy = self.fuzzy_match(tokens, exact)
        phrase = self.phrase_match(tokens)
        proximity = self.proximity_match(tokens)

        all_matches = exact + fuzzy + phrase + proximity
        scores = self.calculate_scores(all_matches)

        proximity_flag_hate = any(m.category == "hate_speech_indicators" for m in proximity)
        proximity_flag_body = any(m.category == "body_shaming" for m in proximity)

        has_attack_signal = any(
            m.category in ("threats", "harassment", "hate_speech_indicators", "body_shaming")
            or (m.category == "insults")
            for m in all_matches
        )
        identity_without_attack = 1 if (scores["identity_count"] > 0 and not has_attack_signal) else 0

        insult_count = sum(1 for m in (exact + fuzzy) if m.category == "insults")
        threat_count = sum(1 for m in phrase if m.category == "threats")

        return {
            "insult_count": insult_count,
            "threat_count": threat_count,
            "hate_score": scores["hate_score"],
            "body_score": scores["body_score"],
            "harassment_score": scores["harassment_score"],
            "supportive_score": scores["supportive_score"],
            "identity_count": scores["identity_count"],
            "max_severity": scores["max_severity"],
            "proximity_flag_hate": int(proximity_flag_hate),
            "proximity_flag_body": int(proximity_flag_body),
            "identity_without_attack_flag": identity_without_attack,
            "overall_lexicon_score": scores["overall_score"],
            "_matches": all_matches,  # kept for explainability/debugging, not a model feature
        }
