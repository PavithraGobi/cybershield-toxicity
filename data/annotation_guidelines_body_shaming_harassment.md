# Annotation Guidelines — body_shaming & harassment

These two categories currently have too few positive examples to trust
(body_shaming: 10, harassment: 8, both below `MIN_RELIABLE_POSITIVES_FOR_SPLIT_EVAL`
= 15 in `core/module14_train_category_models.py`). This document exists so
that new labeled rows are added *consistently*, not just more of them.

## body_shaming

**Label 1 (positive) when:**
- The comment targets someone's weight, height, skin tone/color, face,
  hair, body shape, or general physical appearance.
- It doesn't matter if the word is "soft" (e.g. "nee konjam weight
  reduce pannu" as an unsolicited jab) — if the *target* is the body,
  it's body_shaming.

**Label 0 when:**
- Appearance is mentioned neutrally or positively ("nice dress",
  "you look tired today, rest pannunga").
- The insult targets intelligence/character/actions, not the body
  ("nee romba mokka" — that's `insult`, not `body_shaming`, unless a
  physical attribute is also named).

**Tricky cases to include on purpose:**
- Backhanded compliments ("you look good FOR your size").
- Indirect comparisons ("un friend evlo slim, nee paaru").
- Body-shaming disguised as "health concern" sarcasm.

## harassment

**Label 1 (positive) when:**
- Repeated/targeted intimidation, unwanted persistent contact,
  stalking, doxxing (sharing personal info/location/number), or
  coercive "I'll tell everyone" type pressure.
- A single message can still count if it explicitly threatens to
  expose private information or demands continued unwanted contact.

**Label 0 when:**
- It's a one-off insult with no stalking/exposure/repetition element
  — that's plain `insult`.
- It's a direct physical threat with no
  surveillance/persistence/exposure angle — that's plain `threat`.

**Tricky cases to include on purpose:**
- "Naan unga address theriyum" (implied surveillance, no explicit
  threat of violence — harassment, not threat).
- Doxxing framed as "just sharing", "solla koodathu nu sonna,
  aana..." (implied exposure/blackmail).
- Repeated unwanted contact described in the comment itself
  ("innum eppovume message pandringa da").

## General rules for both

1. **One comment can have multiple positive labels** — don't force a
   single category. A comment can be both `insult` AND `body_shaming`.
2. **Mark genuinely ambiguous rows in `annotator_note`** instead of
   guessing — leave them out of the training set until a second
   annotator agrees, or drop them.
3. **Include hard negatives** — clean comments that *mention* the topic
   (weight, appearance, contact info) without being toxic, so the
   model learns the boundary, not just keyword co-occurrence.
4. **Preserve Tanglish spelling variation** on purpose (mokka/mokkai/
   mocka, fat/fatty/kொழுப்பு-style code-mixing) — don't normalize
   spelling before labeling, since `core/normalizer.py` handles that
   at inference time, and training data should reflect real input.
5. **Target: 50–100 new positives per category**, plus a roughly equal
   number of hard-negative and multi-label overlap examples.
