"""
Utility functions for the test‑case generator.

This module contains helpers for morphological inflection, random
selection and error injection.  The original implementation relied
only on lightweight, rule‑based heuristics to stay dependency‑free.

Optional advanced mode (auto‑detected):
        - If ``spaCy`` and the ``es_core_news_sm`` (or larger) Spanish model
            are installed, limited morphological insights (POS, lemma) are
            used to refine certain degradations (e.g. subject–verb agreement
            swaps) and to choose more natural synonym substitutions.
        - If the ``pattern`` library for Spanish is available, its
            conjugation utilities are consulted for generating alternative
            verb forms when injecting grammar errors.

Both libraries are strictly optional.  Absence of either reverts to
the deterministic heuristic behaviour so datasets remain reproducible
across environments.  Heavy NLP processing is intentionally bounded
to keep generation fast even when advanced mode is active.
"""

from __future__ import annotations

import random
import re
from typing import Dict, List, Tuple, Any, Optional, Iterable

# --- Optional NLP backends -------------------------------------------------
_NLP = None  # spaCy language model instance if available
_HAVE_SPACY = False
_HAVE_PATTERN = False
_HAVE_VECTORS = False  # whether loaded spaCy model has word vectors (md/lg)

try:  # Attempt to load spaCy Spanish model lazily
    import spacy  # type: ignore
    try:
        # Prefer medium model for vectors; fallback to small
        try:
            _NLP = spacy.load("es_core_news_md")
        except Exception:
            _NLP = spacy.load("es_core_news_sm")
        _HAVE_SPACY = True
        # Detect if vectors are available (md/lg models). "has_vector" on a common token is a proxy.
        try:
            _HAVE_VECTORS = _NLP("casa")[0].has_vector  # type: ignore
        except Exception:
            _HAVE_VECTORS = False
    except Exception:  # pragma: no cover - model missing
        _NLP = None
except Exception:  # pragma: no cover - spaCy not installed
    _NLP = None

try:  # pattern (es) for conjugation / pluralisation refinement
    from pattern.es import conjugate as _pattern_conjugate  # type: ignore
    _HAVE_PATTERN = True
except Exception:  # pragma: no cover - pattern not installed
    _HAVE_PATTERN = False


def pluralize(noun: str) -> str:
    """Return the plural form of a Spanish noun using simple rules.

    If the noun ends in a vowel, add ``s``; if it ends in ``z``,
    replace the ``z`` with ``ces``; otherwise add ``es``.  These
    rules cover the majority of regular Spanish nouns.  Irregular
    plurals should be specified explicitly in the configuration.
    """
    # Lowercase to simplify pattern matching.
    word = noun.strip()
    if word.endswith('z'):
        return word[:-1] + 'ces'
    elif word[-1] in 'aeiouáéíóú':
        return word + 's'
    else:
        return word + 'es'


def get_article(entry: Dict[str, Any], number: str = 'sg', article_type: str = 'definite') -> str:
    """Return the appropriate article for an object/place given its gender and number.

    Arguments:
        entry: Dict with keys ``gender``, ``indefinite_article`` and
            ``definite_article``.  The generator passes in the
            relevant object or place entry.
        number: 'sg' for singular or 'pl' for plural.
        article_type: either 'definite' or 'indefinite'.

    ``indefinite_article`` values should be singular forms (``un`` or ``una``).
    This function derives the plural indefinite form by adding ``s``
    when appropriate.
    """
    gender = entry['gender']
    if article_type == 'definite':
        base = entry['definite_article']
        # plural definite articles are los/las
        if number == 'pl':
            return 'los' if gender == 'm' else 'las'
        return base
    else:
        base = entry['indefinite_article']
        if number == 'pl':
            # plural indefinite articles are unos/unas
            return 'unos' if gender == 'm' else 'unas'
        return base


def capitalise_first(s: str) -> str:
    """Capitalise the first character of a string without altering the rest."""
    if not s:
        return s
    return s[0].upper() + s[1:]


def get_colour_form(colour_entry: Dict[str, Any], gender: str, number: str) -> str:
    """Return the correctly inflected colour adjective for a given gender and number."""
    if number == 'pl':
        return colour_entry['masc_plural'] if gender == 'm' else colour_entry['fem_plural']
    else:
        return colour_entry['masc_sing'] if gender == 'm' else colour_entry['fem_sing']


def _collect_syn_pool(entries: Iterable[List[str]]) -> List[str]:
    pool: List[str] = []
    for seq in entries:
        for s in seq:
            if isinstance(s, str):
                pool.append(s.lower())
    # de-duplicate preserving order
    seen = set()
    uniq: List[str] = []
    for w in pool:
        if w not in seen:
            uniq.append(w)
            seen.add(w)
    return uniq


def _embedding_rank(candidates: List[str], anchor_terms: List[str], top_k: int) -> List[str]:
    """Return top-k candidates by average cosine similarity to anchor terms using spaCy vectors.

    Falls back to random shuffle if vectors missing.
    """
    if not (_HAVE_SPACY and _NLP and _HAVE_VECTORS):  # graceful fallback
        random.shuffle(candidates)
        return candidates[:top_k]
    scored: List[Tuple[float, str]] = []
    # Precompute anchor vectors
    anchor_docs = [_NLP(a) for a in anchor_terms if a]
    anchor_vecs = [d[0].vector for d in anchor_docs if len(d)]
    if not anchor_vecs:
        random.shuffle(candidates)
        return candidates[:top_k]
    import numpy as _np  # local import to keep base import fast
    anchor_stack = _np.stack(anchor_vecs)
    for c in candidates:
        doc = _NLP(c)
        if not len(doc) or not doc[0].has_vector:
            continue
        v = doc[0].vector
        # cosine similarity with each anchor then mean
        denom = (_np.linalg.norm(anchor_stack, axis=1) * _np.linalg.norm(v) + 1e-8)
        sims = (anchor_stack @ v) / denom
        mean_sim = float(sims.mean())
        scored.append((mean_sim, c))
    if not scored:  # fallback if none had vectors
        random.shuffle(candidates)
        return candidates[:top_k]
    scored.sort(reverse=True, key=lambda x: x[0])
    ordered = [c for _, c in scored]
    # Ensure we still include items without vectors if needed
    if len(ordered) < top_k:
        leftover = [c for c in candidates if c not in ordered]
        ordered.extend(leftover)
    return ordered[:top_k]


def choose_synonyms(object_entry: Dict[str, Any], verb_entry: Dict[str, Any], avoid_count: int, use_embeddings: bool = True) -> List[str]:
    """Select a set of synonyms (avoid list) with optional embedding ranking.

    Strategy:
        1. Gather raw synonym pool from object + verb entries.
        2. If embeddings available & ``use_embeddings``: rank by similarity to
           anchor terms (object name + verb base) to prioritise *near* synonyms.
        3. Return top ``avoid_count`` unique items.
    """
    raw_pool = _collect_syn_pool([
        object_entry.get('synonyms', []),
        verb_entry.get('synonyms', []),
    ])
    if not raw_pool:
        return []
    if use_embeddings:
        anchors: List[str] = [object_entry.get('name', ''), verb_entry.get('base', '')]
        ranked = _embedding_rank(raw_pool, anchors, avoid_count)
        return ranked
    # basic fallback: random unique sample
    random.shuffle(raw_pool)
    return raw_pool[:avoid_count]


def _accent_strip(word: str) -> str:
    return (word
            .replace('á', 'a')
            .replace('é', 'e')
            .replace('í', 'i')
            .replace('ó', 'o')
            .replace('ú', 'u'))


def _advanced_morph_tokens(sentence: str) -> Optional[List[Any]]:  # spaCy tokens if available
    if not _HAVE_SPACY or _NLP is None:
        return None
    try:
        return list(_NLP(sentence))
    except Exception:  # pragma: no cover - defensive
        return None


def degrade_grammar(sentence: str) -> str:
    """Introduce a grammatical mistake.

    Advanced path (if spaCy present):
        - Prefer altering a finite verb (swap person/number) using pattern
          conjugation if available; else rudimentary transformation.
    Fallback path:
        - Remove an early functional word OR strip accent from final token.
    """
    tokens = sentence.split()
    if not tokens:
        return sentence

    spacy_tokens = _advanced_morph_tokens(sentence)
    if spacy_tokens:
        # Target first finite VERB (AUX or VERB) and attempt malformed conjugation
        for t in spacy_tokens:
            if t.pos_ in {"AUX", "VERB"} and t.morph.get("VerbForm") == ["Fin"]:
                base = t.lemma_ or t.text
                malformed = None
                if _HAVE_PATTERN:
                    # Try changing person/number: choose 3rd plural present
                    try:  # pragma: no cover - pattern path
                        malformed = _pattern_conjugate(base, person=3, number='pl')
                    except Exception:
                        malformed = None
                if not malformed:
                    # Naive heuristic: add 'n' if not present else remove
                    if not t.text.endswith('n'):
                        malformed = t.text + 'n'
                    else:
                        malformed = t.text[:-1] or t.text
                # Rebuild sentence with malformed verb
                chars = list(sentence)
                # Simpler rebuild: reconstruct from tokens
                out_tokens = []
                for tt in spacy_tokens:
                    if tt.i == t.i:
                        out_tokens.append(malformed)
                    else:
                        out_tokens.append(tt.text)
                return ' '.join(out_tokens)
    # Fallback heuristic path:
    for i, tok in enumerate(tokens):
        if tok.lower() in {'el', 'la', 'los', 'las', 'un', 'una', 'unos', 'unas', 'en', 'es', 'son'}:
            del tokens[i]
            return ' '.join(tokens)
    tokens[-1] = _accent_strip(tokens[-1])
    return ' '.join(tokens)


def degrade_concordance(sentence: str, error_detail: str, entry_obj: Dict[str, Any], entry_place: Dict[str, Any], colour_entry: Dict[str, Any]) -> str:
    """Produce a sentence with a concordance (agreement) error.

    Depending on ``error_detail`` the function will target gender or
    number agreement between nouns and their articles/adjectives,
    subject–verb agreement, or pronoun usage.  The caller must
    provide the original answer and relevant entries so that the
    function can infer which words to change.  This implementation
    makes simple substitutions:

    - concordance_gender: swap the article gender or adjective gender.
    - concordance_number: mismatch singular/plural between article and noun.
    - subject_verb_agreement: change the verb from singular to plural or vice versa.
    - pronoun_error: prepend an incorrect personal pronoun (él/ella) to the sentence.
    """
    # Work on a copy of the sentence to avoid mutating the original.
    s = sentence
    # Swap gender agreement
    if error_detail == 'concordance_gender':
        # Swap the first article from el/la/los/las/un/una etc.
        def swap_article(match: re.Match) -> str:
            art = match.group(0).lower()
            swap_map = {
                'el': 'la', 'la': 'el', 'los': 'las', 'las': 'los',
                'un': 'una', 'una': 'un', 'unos': 'unas', 'unas': 'unos'
            }
            return swap_map.get(art, art)
        s = re.sub(r'\b(el|la|los|las|un|una|unos|unas)\b', swap_article, s, count=1, flags=re.IGNORECASE)
        # Also adjust colour gender if present
        for col_form in [colour_entry['masc_sing'], colour_entry['fem_sing'], colour_entry['masc_plural'], colour_entry['fem_plural']]:
            if col_form in s.split():
                # swap gender
                if col_form == colour_entry['masc_sing']:
                    s = s.replace(col_form, colour_entry['fem_sing'])
                elif col_form == colour_entry['fem_sing']:
                    s = s.replace(col_form, colour_entry['masc_sing'])
                elif col_form == colour_entry['masc_plural']:
                    s = s.replace(col_form, colour_entry['fem_plural'])
                elif col_form == colour_entry['fem_plural']:
                    s = s.replace(col_form, colour_entry['masc_plural'])
                break
    elif error_detail == 'concordance_number':
        # Swap number agreement between article and noun
        # Replace singular article with plural or vice versa
        def swap_number_article(match: re.Match) -> str:
            art = match.group(0).lower()
            number_map = {
                'el': 'los', 'la': 'las', 'los': 'el', 'las': 'la',
                'un': 'unos', 'una': 'unas', 'unos': 'un', 'unas': 'una'
            }
            return number_map.get(art, art)
        s = re.sub(r'\b(el|la|los|las|un|una|unos|unas)\b', swap_number_article, s, count=1, flags=re.IGNORECASE)
        # Adjust pluralization of the object or place word
        words = s.split()
        # attempt to pluralize or singularize the first noun after the article
        for i, tok in enumerate(words[:-1]):
            if tok.lower() in {'el', 'la', 'los', 'las', 'un', 'una', 'unos', 'unas'}:
                noun = words[i+1]
                # if plural, singularize by removing trailing s/es; if singular, pluralize
                if noun.endswith('s'):
                    # singularize naive: remove last s or es
                    if noun.endswith('es'):
                        words[i+1] = noun[:-2]
                    else:
                        words[i+1] = noun[:-1]
                else:
                    words[i+1] = pluralize(noun)
                s = ' '.join(words)
                break
    elif error_detail == 'subject_verb_agreement':
        if _HAVE_SPACY and _NLP is not None:
            try:
                doc = _NLP(s)
                new_tokens = []
                swapped = False
                for tok in doc:
                    if not swapped and tok.pos_ in {"AUX", "VERB"} and tok.morph.get("VerbForm") == ["Fin"]:
                        malformed = tok.text
                        if _HAVE_PATTERN:
                            try:  # choose an alternate number (flip singular/plural)
                                number = 'pl' if 'Number=Sing' in tok.morph else 'sg'
                                malformed = _pattern_conjugate(tok.lemma_, person=3, number=number) or tok.text
                            except Exception:
                                pass
                        else:
                            malformed = tok.text + ('n' if not tok.text.endswith('n') else '')
                        new_tokens.append(malformed)
                        swapped = True
                    else:
                        new_tokens.append(tok.text)
                s = ' '.join(new_tokens)
            except Exception:  # pragma: no cover
                pass
        else:
            # Heuristic swap fallback
            s = re.sub(r'\bestá\b', 'están', s)
            s = re.sub(r'\bes\b', 'son', s)
            s = re.sub(r'\bson\b', 'es', s)
            s = re.sub(r'\bestán\b', 'está', s)
    elif error_detail == 'pronoun_error':
        # Prepend an incorrect pronoun (él/ella) based on opposite gender
        pronoun = 'él' if entry_obj['gender'] == 'f' else 'ella'
        s = f"{capitalise_first(pronoun)} {s}"
    return s


def reorder_words(sentence: str) -> str:
    """Create a word order error by moving the subject to the end.

    For a sentence of the form "X Y Z", this function swaps the
    first and last chunks.  When the sentence is very short, the
    original sentence is returned unchanged.
    """
    parts = sentence.split(',')  # handle commas
    # Focus on the first clause before a comma or full stop
    clause = parts[0]
    tokens = clause.split()
    if len(tokens) <= 3:
        # minimal sentence; just reverse the word order
        return ' '.join(reversed(tokens))
    # Move the subject (first two words) to the end
    subject = tokens[:2]
    rest = tokens[2:]
    new_tokens = rest + subject
    return ' '.join(new_tokens)


def incomplete(sentence: str) -> str:
    """Produce an incomplete sentence by omitting its subject or verb.

    For a simple answer like "El libro está en la mesa.", the
    function might return "En la mesa.".  For a name answer like
    "Me llamo Ana.", it might return simply "Ana.".
    """
    # Remove the first two words to drop subject and verb
    tokens = sentence.split()
    if len(tokens) > 2:
        return ' '.join(tokens[2:])
    elif tokens:
        return tokens[-1]
    else:
        return sentence


def other_error(sentence: str, entry_obj: Dict[str, Any], colour_entry: Dict[str, Any]) -> Tuple[str, str]:
    """Introduce an 'other' error.  Returns the mutated sentence and a detail.

    Two strategies are used:
    - Pronoun misuse: prepend an inappropriate pronoun to a noun.
    - Lexical substitution: replace the noun with a diminutive or a
      synonym from the object's pool to trigger the hint engine.
    The detail string describes the type of error created.
    """
    if random.random() < 0.5:
        # Pronoun misuse
        pronoun = 'él' if entry_obj['gender'] == 'f' else 'ella'
        mutated = f"{capitalise_first(pronoun)} {sentence}"
        return mutated, "pronoun_misuse"
    else:
        # Swap the noun for a synonym or diminutive
        words = sentence.split()
        # find the noun (object) in sentence and replace it
        for i, w in enumerate(words):
            if w.lower() == entry_obj['name']:
                syns = entry_obj.get('synonyms', [])
                if syns:
                    replacement = random.choice(syns)
                    words[i] = replacement
                    return ' '.join(words), "lexical_substitution"
        return sentence, "unknown_other"


def wrong_fact(sentence: str, obj_entry: Dict[str, Any], place_entry: Dict[str, Any], colour_entry: Dict[str, Any], names: List[str], numbers: List[int]) -> str:
    """Generate a factually incorrect answer by changing key information.

    Depending on the structure of the sentence the function will swap
    the place, colour, name or count.  For location answers it selects
    a different place; for colour answers it chooses a different
    colour; for name answers it selects a different name; for count
    answers it picks another number.  For want/like/have answers it
    substitutes the object with another one.
    """
    s = sentence
    # Wrong place
    if ' está en ' in s:
        s_parts = s.split(' está en ')
        left, right = s_parts[0], s_parts[1]
        # right contains article and place followed by period
        pieces = right.split()
        if pieces:
            # choose a different place article+name
            # We require a list of all places; the caller must supply
            # place_entry is the correct place; we will choose another from
            # caller's list stored outside this function
            return None  # handled externally
    # Wrong colour
    if s.startswith('Es '):
        return None  # handle externally in generator
    # Wrong name
    if s.startswith('Me llamo '):
        return None  # handle externally in generator
    # Wrong count
    if s.startswith('Hay '):
        return None  # handle externally in generator
    # Wrong object for want/like/have
    return None


def vague_answer(sentence: str) -> str:
    """Make a sentence less specific by dropping key details.

    For location answers returns "Está en el cuarto" or "En la habitación";
    for colour answers returns "Es de color"; for name returns
    "Me llamo"; for count returns "Hay varios"; for want/like/have
    returns "Un objeto".  Fallback is to truncate the last word.
    """
    if ' está en ' in sentence:
        # remove specific place
        return 'Está en la habitación.'
    if sentence.startswith('Es '):
        return 'Es de color.'
    if sentence.startswith('Me llamo '):
        return 'Me llamo.'
    if sentence.startswith('Hay '):
        return 'Hay varios.'
    if sentence.startswith(('Quiero', 'Me gusta', 'Tengo')):
        return 'Un objeto.'
    # default: drop the last word
    words = sentence.split()
    if len(words) > 1:
        return ' '.join(words[:-1]) + '.'
    return sentence


def build_hint(expected: str, error_type: int, level: int) -> str:
    """Construct a hint message based on the expected answer, error type and level.

    Level 1 hints whisper a short clue using italics.  Levels 2–5
    progressively reveal more of the correct answer using bold to
    emphasise the provided segment.  See the specification in
    config_hints.yaml for details.
    """
    # Mapping of error types to hint messages for level 1
    whisper_messages = {
        1: 'Revisa la gramática.',
        2: 'Revisa la concordancia.',
        3: 'Mira el orden de las palabras.',
        4: 'La frase está incompleta.',
        5: 'Hay un error diferente.',
        6: 'Verifica el dato.',
        7: 'Sé más específico.',
    }
    if level == 1:
        msg = whisper_messages.get(error_type, 'Revisa tu respuesta.')
        return f"__{msg}__"
    # Split expected answer into tokens; remove trailing period for easier
    # manipulations and add it back at the end if necessary.
    sentence = expected.strip()
    has_period = sentence.endswith('.')
    if has_period:
        sentence = sentence[:-1]
    tokens = sentence.split()
    if not tokens:
        return ''
    if level == 2:
        # Provide the first two words
        snippet = ' '.join(tokens[:2])
        return f"**{snippet} ...**"
    if level == 3:
        # Provide the first two words and the first letter of the third
        if len(tokens) >= 3:
            snippet = ' '.join(tokens[:2]) + ' ' + tokens[2][0]
            return f"**{snippet}...**"
        else:
            return f"**{' '.join(tokens)}**"
    if level == 4:
        # Provide the first two words and the first two letters of the third
        if len(tokens) >= 3:
            snippet = ' '.join(tokens[:2]) + ' ' + tokens[2][:2]
            return f"**{snippet}...**"
        else:
            return f"**{' '.join(tokens)}**"
    if level == 5:
        # Provide almost the full answer minus the last syllable (approx. two letters)
        truncated = sentence
        if len(sentence) > 2:
            truncated = sentence[:-2]
        return f"**{truncated}**"
    # Default fallback
    return f"__Pista no disponible.__"


# ------------------------- Label Framework Helpers -----------------------

def mispronounce(sentence: str) -> str:
    """Introduce simple mispronunciation-like orthographic changes.

    The goal is to keep the content intact while simulating likely child
    phonetic spellings. Conservative, single-pass substitutions are applied:
      - ll -> y (yeísmo)
      - v -> b (confusion)
      - c (before e/i) -> s (seseo)
      - qu -> k (simplification)
      - es- at start -> eh- (as in example "están" -> "ehtán")
    Only a subset of tokens is altered (1–2 per sentence) to avoid over-noise.
    """
    tokens = sentence.split()
    if not tokens:
        return sentence
    # Choose up to two tokens to alter (skip very short tokens and punctuation)
    idxs = [i for i, t in enumerate(tokens) if t.isalpha() and len(t) > 2]
    random.shuffle(idxs)
    idxs = idxs[: max(1, min(2, len(idxs)))]
    def _mutate(tok: str) -> str:
        t = tok
        # start-of-word 'es' -> 'eh'
        t = re.sub(r'^Es', 'Eh', t)
        t = re.sub(r'^es', 'eh', t)
        # ll -> y
        t = t.replace('ll', 'y').replace('LL', 'Y')
        # qu -> k
        t = t.replace('que', 'ke').replace('qui', 'ki').replace('Qu', 'K')
        # v -> b
        t = re.sub('v', 'b', t)
        t = re.sub('V', 'B', t)
        # c before e/i -> s
        t = re.sub(r'c([eiéí])', r's\1', t)
        return t
    for i in idxs:
        tokens[i] = _mutate(tokens[i])
    return ' '.join(tokens)


# ------------------------- Validation & Stats -----------------------------

def validate_distribution(chosen_counts: Dict[int, int], target: Dict[int, int], tolerance: float = 0.05) -> Dict[str, Any]:
    """Validate achieved error distribution vs target; return report dict.

    tolerance: allowed relative deviation per error code (e.g. 0.05 = 5%).
    Report fields: per_code deviations, pass (bool), total_samples.
    """
    report: Dict[str, Any] = {"codes": {}, "pass": True, "total": sum(chosen_counts.values())}
    for code, desired in target.items():
        got = chosen_counts.get(code, 0)
        dev = 0.0 if desired == 0 else (got - desired) / desired
        ok = abs(dev) <= tolerance
        if not ok:
            report["pass"] = False
        report["codes"][code] = {"desired": desired, "actual": got, "rel_delta": round(dev, 4), "ok": ok}
    return report


def compute_basic_stats(sentences: List[str]) -> Dict[str, Any]:
    """Return corpus-level stats: token counts, type/token ratio, avg length."""
    if not sentences:
        return {}
    # lightweight tokenisation (split); advanced path uses spaCy if present
    if _HAVE_SPACY and _NLP is not None:
        docs = [_NLP(s) for s in sentences]
        token_lists = [[t.text.lower() for t in d if not t.is_space] for d in docs]
    else:
        token_lists = [s.lower().split() for s in sentences]
    all_tokens = [tok for seq in token_lists for tok in seq]
    vocab = set(all_tokens)
    avg_len = sum(len(seq) for seq in token_lists) / len(token_lists)
    return {
        "num_sentences": len(sentences),
        "total_tokens": len(all_tokens),
        "vocab_size": len(vocab),
        "type_token_ratio": round(len(vocab) / max(1, len(all_tokens)), 4),
        "avg_tokens_per_sentence": round(avg_len, 2),
    }


# ------------------------- Backend Introspection -------------------------

def get_backend_info() -> Dict[str, Any]:
    """Return details about the NLP backend used for generation.

    Keys: have_spacy, have_pattern, have_vectors, spacy_model
    """
    model = None
    if _HAVE_SPACY and _NLP is not None:
        try:
            meta = getattr(_NLP, 'meta', {})
            model = meta.get('name') or meta.get('lang') or 'spacy_es'
        except Exception:  # pragma: no cover
            model = 'spacy_es'
    return {
        'have_spacy': bool(_HAVE_SPACY and _NLP is not None),
        'have_pattern': _HAVE_PATTERN,
        'have_vectors': _HAVE_VECTORS,
        'spacy_model': model,
    }


# ------------------------- Embedding & Similarity -------------------------
def get_sentence_vector(text: str) -> Optional[List[float]]:
    """Return a dense vector for the sentence if spaCy vectors are available.

    For "md"/"lg" models this uses real vectors. For "sm" models this often
    returns a zero vector; we guard against that by returning None when the
    norm is effectively zero. Returns None if spaCy is not available.
    """
    if not (_HAVE_SPACY and _NLP is not None):
        return None
    try:
        doc = _NLP(text)
        # Prefer token average when vectors exist
        if any(t.has_vector for t in doc):  # type: ignore[attr-defined]
            vec = doc.vector
            # Avoid all-zeros vectors
            try:
                import numpy as _np
                if float(_np.linalg.norm(vec)) < 1e-8:
                    return None
            except Exception:
                pass
            return vec.tolist()
        return None
    except Exception:
        return None


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """Compute cosine similarity for two equal-length vectors.

    Returns 0.0 if a numerical issue occurs.
    """
    try:
        import numpy as _np
        v1 = _np.array(vec1, dtype=_np.float32)
        v2 = _np.array(vec2, dtype=_np.float32)
        denom = float(_np.linalg.norm(v1) * _np.linalg.norm(v2))
        if denom == 0.0:
            return 0.0
        return float(v1.dot(v2) / denom)
    except Exception:
        return 0.0


def simple_word_overlap_similarity(text1: str, text2: str) -> float:
    """Jaccard similarity over lowercased whitespace tokens.

    This is a lightweight fallback when embeddings aren't available.
    """
    s1 = set(text1.lower().split())
    s2 = set(text2.lower().split())
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    inter = len(s1 & s2)
    union = len(s1 | s2)
    return inter / union if union > 0 else 0.0