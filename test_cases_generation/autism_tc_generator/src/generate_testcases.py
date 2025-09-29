"""
generate_testcases
===================

Entry‑point script for constructing test suites for the TEA‑2 language
model evaluation services.  The generator reads a YAML
configuration file describing one of the three services
(`rephrasing`, `evaluation`, or `hints`) and produces the
corresponding number of examples.  Each service has its own
structure and error injection logic, defined in the
configuration file and implemented in utility functions.

Usage
-----

```
python generate_testcases.py --config path/to/config.yaml --outdir results
```

This command writes a JSONL file into the specified output
directory.  The filename is derived from the service name and
sample count (e.g. ``evaluation_1000.jsonl``).  If the output
directory does not exist it will be created.  Use the
``--seed`` option to reproduce the same random sample ordering.

Design
------

The generator is modular: each service is processed by a
dedicated function.  For evaluation and hints the script
creates context using the same question templates.  Error
simulation relies on helper functions in ``utils.py``.  The
configuration can specify synonym lists, colour agreement forms,
question templates and desired distributions of error types or
hint levels.  Expanding the YAML pools automatically enriches
the generated dataset without changing code.

Originally the implementation avoided heavy NLP dependencies,
consulting only config‑provided synonym lists plus minimal
heuristics in ``utils.py`` for pluralisation, article selection
and agreement errors.  An optional "advanced linguistic mode"
now activates automatically if ``spaCy`` (with a Spanish model
such as ``es_core_news_sm``) and/or ``pattern`` are installed.
In that case, verb conjugation and agreement degradations can
use richer morphological signals, yielding more naturalistic
error variants.  Absence of these libraries keeps behaviour
unchanged (graceful fallback) so portability is preserved.

"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any, Dict, List, Tuple

import yaml

from .utils import (
    pluralize,
    get_article,
    capitalise_first,
    get_colour_form,
    choose_synonyms,
    degrade_grammar,
    degrade_concordance,
    reorder_words,
    incomplete,
    other_error,
    vague_answer,
    build_hint,
    validate_distribution,
    compute_basic_stats,
    mispronounce,
    get_backend_info,
    get_sentence_vector,
    cosine_similarity,
    simple_word_overlap_similarity,
)


def ensure_outdir(outdir: str) -> None:
    """Create the output directory if it does not exist."""
    if not os.path.exists(outdir):
        os.makedirs(outdir, exist_ok=True)


def load_yaml(path: str) -> Dict[str, Any]:
    """Load a YAML file and return a Python dict."""
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def generate_rephrasing(config: Dict[str, Any], outdir: str) -> str:
    """Generate rephrasing test cases from the given configuration.

    Returns the path to the output JSONL file.
    """
    count = config.get('counts', 0)
    objects = config['objects']
    verbs = config['verbs']
    templates = config['templates']
    avoid_count = config.get('avoid_count', 2)
    use_embeddings = config.get('embedding_synonyms', True)
    # Similarity-based deduplication for variety
    similarity_threshold = float(config.get('similarity_threshold', 0.85))
    max_attempts_multiplier = int(config.get('max_attempts_multiplier', 5))
    use_embedding_similarity = bool(config.get('use_embedding_similarity', True))
    # Variety controls
    allow_plural = bool(config.get('allow_plural', True))
    plural_probability = float(config.get('plural_probability', 0.25))
    definite_probability = float(config.get('definite_probability', 0.2))
    use_colour_adj = bool(config.get('use_colour_adj', True))
    colour_probability = float(config.get('colour_probability', 0.5))
    colours = config.get('colours', [])
    add_suffix_please = bool(config.get('add_suffix_please', True))
    please_probability = float(config.get('please_probability', 0.15))
    report_stats = config.get('report_stats', True)
    style_expectation = config.get(
        'style_expectation',
        'Nivel 2 TEA: oraciones cortas, lenguaje literal.'
    )

    out_path = os.path.join(outdir, f"rephrasing_{count}.jsonl")
    sentences: List[str] = []
    seen_vectors: List[List[float]] = []
    attempts = 0
    target = count
    max_attempts = max(count * max_attempts_multiplier, count + 1000)
    backend = get_backend_info()
    print(f"[rephrasing] target={count} | sim_thr={similarity_threshold} | emb_sim={use_embedding_similarity} | backend={backend}")
    with open(out_path, 'w', encoding='utf-8') as f:
        idx = 1
        while idx <= target and attempts < max_attempts:
            attempts += 1
            obj = random.choice(objects)
            verb = random.choice(verbs)
            tpl = random.choice(templates)
            # Number and article type
            number = 'sg'
            if allow_plural and random.random() < plural_probability:
                number = 'pl'
            article_type = 'definite' if random.random() < definite_probability else 'indefinite'
            art = get_article(obj, number=number, article_type=article_type)
            # Object surface form
            object_word = obj['name'] if number == 'sg' else obj.get('plural') or pluralize(obj['name'])
            # Optional colour adjective with agreement
            colour_piece = ''
            if use_colour_adj and colours and random.random() < colour_probability:
                colour = random.choice(colours)
                colour_form = get_colour_form(colour, obj['gender'], 'pl' if number == 'pl' else 'sg')
                colour_piece = f" {colour_form}"
            # Fill in the template; avoid extra period
            sentence = tpl.format(indefinite_article=art, object=f"{object_word}{colour_piece}").strip()
            # Optional polite suffix keeps within 3-8 words usually
            if add_suffix_please and random.random() < please_probability:
                sentence = f"{sentence} por favor"
            candidate = (sentence + '.').strip()
            # Similarity check against accepted sentences
            is_similar = False
            sim_dbg = None
            if use_embedding_similarity and backend.get('have_spacy'):
                vec = get_sentence_vector(candidate)
                if vec is not None and seen_vectors:
                    # compute max similarity with prior vectors
                    max_sim = 0.0
                    for prev in seen_vectors:
                        s = cosine_similarity(vec, prev)
                        if s > max_sim:
                            max_sim = s
                            if max_sim >= similarity_threshold:
                                break
                    if max_sim >= similarity_threshold:
                        is_similar = True
                        sim_dbg = max_sim
                # if no vectors, fallback to word overlap
                if vec is None and sentences:
                    max_sim = max(simple_word_overlap_similarity(candidate, s) for s in sentences)
                    if max_sim >= similarity_threshold:
                        is_similar = True
                        sim_dbg = max_sim
            else:
                # purely token Jaccard
                if sentences:
                    max_sim = max(simple_word_overlap_similarity(candidate, s) for s in sentences)
                    if max_sim >= similarity_threshold:
                        is_similar = True
                        sim_dbg = max_sim
            if is_similar:
                # Skip candidate to encourage variety
                continue
            # Compose the avoid list: synonyms from object and verb pools
            avoid = choose_synonyms(obj, verb, avoid_count, use_embeddings=use_embeddings)
            example = {
                'id': idx,
                'service': 'rephrasing',
                'sentence': candidate,  # ensure full stop for consistency
                'avoid': avoid,
                'style_expectation': style_expectation,
                'language': 'es',
            }
            f.write(json.dumps(example, ensure_ascii=False) + '\n')
            sentences.append(candidate)
            # record vector if available for faster future checks
            if use_embedding_similarity:
                vec = get_sentence_vector(candidate)
                if vec is not None:
                    seen_vectors.append(vec)
            idx += 1
    if len(sentences) < target:
        print(f"[rephrasing] warning: produced {len(sentences)} < target {target} after {attempts} attempts; consider lowering similarity_threshold or raising max_attempts_multiplier")
    # Optional stats file
    if report_stats:
        stats = compute_basic_stats(sentences)
        with open(out_path.replace('.jsonl', '_stats.json'), 'w', encoding='utf-8') as sf:
            json.dump(stats, sf, ensure_ascii=False, indent=2)
    return out_path


def build_expected_answer(template_id: str, fields: Dict[str, Any], obj: Dict[str, Any], place: Dict[str, Any], colour: Dict[str, Any], name: str, count: int) -> Tuple[str, str]:
    """Return a question and expected answer pair based on the template id and field selections.

    The returned tuple is (question, expected).  The object, place,
    colour, name and count values must be provided by the caller.
    """
    # Determine articles and forms as needed
    def_art_obj = get_article(obj, number='sg', article_type='definite')
    def_art_obj_cap = capitalise_first(def_art_obj)
    def_art_place = get_article(place, number='sg', article_type='definite')
    def_art_place_cap = capitalise_first(def_art_place)
    ind_article_obj = get_article(obj, number='sg', article_type='indefinite')
    colour_form = get_colour_form(colour, obj['gender'], 'sg')
    object_plural = obj['plural']
    # Compose question and expected strings
    if template_id == 'location':
        question = f"¿Dónde está {def_art_obj} {obj['name']}?"
        expected = f"{def_art_obj_cap} {obj['name']} está en {def_art_place} {place['name']}."
    elif template_id == 'colour':
        question = f"¿De qué color es {def_art_obj} {obj['name']}?"
        expected = f"Es {colour_form}."
    elif template_id == 'name':
        question = "¿Cómo te llamas?"
        expected = f"Me llamo {name}."
    elif template_id == 'count':
        # For count questions we use plural forms and numbers
        object_plural_form = object_plural
        question = f"¿Cuántos {object_plural_form} hay?"
        expected = f"Hay {count} {object_plural_form}."
    elif template_id == 'want':
        question = "¿Qué quieres?"
        expected = f"Quiero {ind_article_obj} {obj['name']}."
    elif template_id == 'like':
        question = "¿Qué te gusta?"
        expected = f"Me gusta {ind_article_obj} {obj['name']}."
    elif template_id == 'have':
        question = "¿Qué tienes?"
        expected = f"Tengo {ind_article_obj} {obj['name']}."
    else:
        raise ValueError(f"Unknown template id: {template_id}")
    return question, expected


def choose_error_type(distribution: Dict[int, int]) -> int:
    """Randomly choose an error type according to a distribution mapping.

    The distribution dict maps error codes to counts; it is
    normalised inside this function to probabilities.  If the
    distribution sums to zero the function returns 0 indicating
    no error.
    """
    total = sum(distribution.values())
    if total == 0:
        return 0
    # Build cumulative distribution
    cumulative = []
    acc = 0
    for k, v in distribution.items():
        acc += v
        cumulative.append((k, acc))
    r = random.randint(1, total)
    for code, threshold in cumulative:
        if r <= threshold:
            return code
    return 0


def generate_evaluation(config: Dict[str, Any], outdir: str) -> str:
    """Generate evaluation test cases based on the evaluation config.

    Returns the path to the output JSONL file.
    """
    count = config.get('counts', 0)
    names = config['names']
    numbers = config['numbers']
    objects = config['objects']
    places = config['places']
    colours = config['colours']
    question_templates = config['question_templates']
    error_distribution = config.get('error_distribution', {})
    enforce_exact = config.get('enforce_exact_error_distribution', False)
    report_stats = config.get('report_stats', True)
    concordance_taxonomy = config.get('concordance_taxonomy', [])

    out_path = os.path.join(outdir, f"evaluation_{count}.jsonl")
    achieved_counts: Dict[int, int] = {}
    sentences: List[str] = []
    # Pre-build exact list of error types if strict enforcement requested
    error_sequence: List[int]
    if enforce_exact and error_distribution:
        seq: List[int] = []
        for code, c_val in error_distribution.items():
            seq.extend([code] * c_val)
        # If mismatch with count, adjust by trimming or padding zeros
        if len(seq) > count:
            random.shuffle(seq)
            error_sequence = seq[:count]
        elif len(seq) < count:
            seq.extend([0] * (count - len(seq)))
            error_sequence = seq
        else:
            error_sequence = seq
        random.shuffle(error_sequence)
    else:
        error_sequence = []  # will sample on the fly
    with open(out_path, 'w', encoding='utf-8') as f:
        for idx in range(1, count + 1):
            # Randomly select a question template
            qt = random.choice(question_templates)
            template_id = qt['id']
            # Randomly choose relevant fields
            obj = random.choice(objects)
            place = random.choice(places)
            colour = random.choice(colours)
            name = random.choice(names)
            number = random.choice(numbers)
            # Generate question and expected answer
            question, expected = build_expected_answer(
                template_id,
                fields={},
                obj=obj,
                place=place,
                colour=colour,
                name=name,
                count=number,
            )
            # Determine error type for this sample
            if error_sequence:
                error_type = error_sequence[idx - 1]
            else:
                error_type = choose_error_type(error_distribution)
            student_answer = expected  # default to correct
            error_detail_list: List[Dict[str, Any]] = []
            if error_type == 1:
                student_answer = degrade_grammar(expected)
                error_detail_list.append({'type': 1})
            elif error_type == 2:
                # Choose a concordance detail
                detail = random.choice(concordance_taxonomy) if concordance_taxonomy else ''
                student_answer = degrade_concordance(expected, detail, obj, place, colour)
                entry = {'type': 2}
                if detail:
                    entry['detail'] = detail
                error_detail_list.append(entry)
            elif error_type == 3:
                student_answer = reorder_words(expected)
                error_detail_list.append({'type': 3})
            elif error_type == 4:
                student_answer = incomplete(expected)
                error_detail_list.append({'type': 4})
            elif error_type == 5:
                mutated, detail = other_error(expected, obj, colour)
                student_answer = mutated
                error_detail_list.append({'type': 5, 'detail': detail})
            elif error_type == 6:
                # Factually incorrect: change a key element
                # For each template type, swap the relevant fact
                if template_id == 'location':
                    # Choose a different place
                    other_places = [p for p in places if p != place]
                    new_place = random.choice(other_places)
                    # Build wrong answer
                    student_answer = f"{capitalise_first(get_article(obj, 'sg', 'definite'))} {obj['name']} está en {get_article(new_place, 'sg', 'definite')} {new_place['name']}."
                elif template_id == 'colour':
                    # Choose different colour but match gender/number of object
                    other_colours = [c for c in colours if c != colour]
                    new_colour = random.choice(other_colours)
                    form = get_colour_form(new_colour, obj['gender'], 'sg')
                    student_answer = f"Es {form}."
                elif template_id == 'name':
                    other_names = [n for n in names if n != name]
                    new_name = random.choice(other_names)
                    student_answer = f"Me llamo {new_name}."
                elif template_id == 'count':
                    other_numbers = [n for n in numbers if n != number]
                    new_number = random.choice(other_numbers)
                    student_answer = f"Hay {new_number} {obj['plural']}."
                elif template_id in ('want', 'like', 'have'):
                    other_objects = [o for o in objects if o != obj]
                    new_obj = random.choice(other_objects)
                    art = get_article(new_obj, 'sg', 'indefinite')
                    if template_id == 'want':
                        student_answer = f"Quiero {art} {new_obj['name']}."
                    elif template_id == 'like':
                        student_answer = f"Me gusta {art} {new_obj['name']}."
                    elif template_id == 'have':
                        student_answer = f"Tengo {art} {new_obj['name']}."
                error_detail_list.append({'type': 6})
            elif error_type == 7:
                student_answer = vague_answer(expected)
                error_detail_list.append({'type': 7})
            else:
                # No error: still include type 0 for completeness
                error_detail_list.append({'type': 0})
            achieved_counts[error_type] = achieved_counts.get(error_type, 0) + 1
            example = {
                'id': idx,
                'service': 'evaluation',
                'question': question,
                'expected_answer': expected,
                'student_answer': student_answer,
                'errors': error_detail_list,
                'language': 'es',
            }
            f.write(json.dumps(example, ensure_ascii=False) + '\n')
            sentences.append(student_answer)
    # Validation & stats outputs
    if report_stats:
        report = validate_distribution(achieved_counts, error_distribution) if error_distribution else {}
        stats = compute_basic_stats(sentences)
        summary = {
            'error_distribution_report': report,
            'basic_stats': stats,
        }
        with open(out_path.replace('.jsonl', '_summary.json'), 'w', encoding='utf-8') as sf:
            json.dump(summary, sf, ensure_ascii=False, indent=2)
    return out_path


def generate_hints(config: Dict[str, Any], outdir: str) -> str:
    """Generate hint test cases based on the hints config.

    Returns the path to the output JSONL file.
    """
    total = config.get('counts', 0)
    hint_levels = config['hint_levels']
    error_types = config['error_types']
    names = config['names']
    numbers = config['numbers']
    objects = config['objects']
    places = config['places']
    colours = config['colours']
    question_templates = config['question_templates']

    # Precompute per-level counts
    # Ensure the sum of level counts equals total
    if sum(hint_levels.values()) != total:
        raise ValueError("Sum of hint level counts must equal 'counts'")

    out_path = os.path.join(outdir, f"hints_{total}.jsonl")
    report_stats = config.get('report_stats', True)
    sentences: List[str] = []
    with open(out_path, 'w', encoding='utf-8') as f:
        idx = 1
        # For each level allocate the specified number of examples
        for level, level_count in hint_levels.items():
            for _ in range(level_count):
                # Randomly choose an error type for this hint
                error_type = random.choice(error_types)
                # Randomly choose a question template
                qt = random.choice(question_templates)
                template_id = qt['id']
                # Choose fields
                obj = random.choice(objects)
                place = random.choice(places)
                colour = random.choice(colours)
                name = random.choice(names)
                number = random.choice(numbers)
                # Build question/expected
                question, expected = build_expected_answer(
                    template_id,
                    fields={},
                    obj=obj,
                    place=place,
                    colour=colour,
                    name=name,
                    count=number,
                )
                # Compose hint message
                hint = build_hint(expected, error_type, level)
                example = {
                    'id': idx,
                    'service': 'hints',
                    'question': question,
                    'expected_answer': expected,
                    'error_type': error_type,
                    'hint_level': level,
                    'hint': hint,
                    'language': 'es',
                }
                f.write(json.dumps(example, ensure_ascii=False) + '\n')
                idx += 1
                sentences.append(expected)
    if report_stats:
        stats = compute_basic_stats(sentences)
        with open(out_path.replace('.jsonl', '_stats.json'), 'w', encoding='utf-8') as sf:
            json.dump(stats, sf, ensure_ascii=False, indent=2)
    return out_path


# ------------------ Label-based Evaluation (AC/APC/...) ------------------

def _label_error_part(expected: str, label: str) -> str:
    """Derive error_part based on label policy.

    - AC/CC -> empty string
    - Others -> default to expected (or the missing fragment for APC/AIG/AIM/AIU/AIMUG heuristics)
    """
    if label in {"AC", "CC"}:
        return ""
    # For APC and AIG aim to surface the subject+verb or full expected
    if label == "APC":
        # Heuristic: return first two tokens of expected
        toks = expected.split()
        return ' '.join(toks[:2]) if len(toks) >= 2 else expected
    if label in {"AIG", "AIM", "AIU", "AIMUG", "AI", "SS", "REP"}:
        return expected
    return expected


def generate_evaluate_labels(config: Dict[str, Any], outdir: str) -> str:
    """Generate 10k evaluation items with the requested label framework.

    Output JSON per line includes the strict fields for grading plus inputs:
        {"rationale": str, "label": str, "error_part": str,
         "question": str, "expected": str, "answer": str}
    """
    total = config.get('counts', 10000)
    # Pools reused from classic evaluation config
    names = config['names']
    numbers = config['numbers']
    objects = config['objects']
    places = config['places']
    colours = config['colours']
    question_templates = config['question_templates']

    # Balanced distribution across labels
    labels = [
        "AC", "APC", "AIM", "AIU", "AIG", "AIMUG", "AI", "SS", "CC", "REP"
    ]
    per_label = total // len(labels)
    remainder = total - per_label * len(labels)
    label_bag: List[str] = []
    for lab in labels:
        label_bag.extend([lab] * per_label)
    # Distribute any remainder starting from AC onwards
    for i in range(remainder):
        label_bag.append(labels[i % len(labels)])
    random.shuffle(label_bag)

    out_path = os.path.join(outdir, f"evaluate_labels_{total}.jsonl")
    # Log backend info and show a couple transformation examples
    backend = get_backend_info()
    mode = "advanced (spaCy/Pattern)" if backend['have_spacy'] or backend['have_pattern'] else "heuristic"
    print(f"[evaluate-labels] backend: {mode} | spacy_model={backend['spacy_model']} | vectors={backend['have_vectors']}")
    with open(out_path, 'w', encoding='utf-8') as f:
        for idx in range(total):
            lab = label_bag[idx]
            # Build context
            qt = random.choice(question_templates)
            template_id = qt['id']
            obj = random.choice(objects)
            place = random.choice(places)
            colour = random.choice(colours)
            name = random.choice(names)
            number = random.choice(numbers)
            question, expected = build_expected_answer(
                template_id, {}, obj, place, colour, name, number
            )
            answer = expected  # start from correct
            rationale = ""
            # Craft answer based on label
            if lab == "AC":
                rationale = "Coincide con la respuesta esperada"
            elif lab == "APC":
                answer = incomplete(expected)
                rationale = "Contenido correcto pero incompleto"
            elif lab == "AIM":
                answer = mispronounce(expected)
                rationale = "Pronunciación ortográfica alterada sin cambiar el contenido"
            elif lab == "AIU":
                answer = reorder_words(expected)
                rationale = "Palabras correctas pero en orden incorrecto"
            elif lab == "AIG":
                # On first few items print before/after to show transformation style
                if idx < 3:
                    before = expected
                    after = degrade_grammar(expected)
                    print(f"[AIG demo] before='{before}' | after='{after}'")
                    answer = after
                else:
                    answer = degrade_grammar(expected)
                rationale = "Error gramatical/concordancia"
            elif lab == "AIMUG":
                tmp = mispronounce(expected)
                tmp = reorder_words(tmp)
                answer = degrade_grammar(tmp)
                rationale = "Errores de pronunciación, orden y gramática combinados"
            elif lab == "AI":
                # Make fact contradict expected depending on template
                if template_id == 'location':
                    other_places = [p for p in places if p != place]
                    new_place = random.choice(other_places)
                    answer = f"{capitalise_first(get_article(obj, 'sg', 'definite'))} {obj['name']} está en {get_article(new_place, 'sg', 'definite')} {new_place['name']}."
                elif template_id == 'colour':
                    other_colours = [c for c in colours if c != colour]
                    new_colour = random.choice(other_colours)
                    form = get_colour_form(new_colour, obj['gender'], 'sg')
                    answer = f"Es {form}."
                elif template_id == 'name':
                    other_names = [n for n in names if n != name]
                    new_name = random.choice(other_names)
                    answer = f"Me llamo {new_name}."
                elif template_id == 'count':
                    other_numbers = [n for n in numbers if n != number]
                    new_number = random.choice(other_numbers)
                    answer = f"Hay {new_number} {obj['plural']}."
                else:
                    other_objects = [o for o in objects if o != obj]
                    new_obj = random.choice(other_objects)
                    art = get_article(new_obj, 'sg', 'indefinite')
                    if template_id == 'want':
                        answer = f"Quiero {art} {new_obj['name']}."
                    elif template_id == 'like':
                        answer = f"Me gusta {art} {new_obj['name']}."
                    elif template_id == 'have':
                        answer = f"Tengo {art} {new_obj['name']}."
                rationale = "Contenido contradictorio con la respuesta esperada"
            elif lab == "SS":
                answer = "Me gusta el helado."
                rationale = "Tema irrelevante, no responde a la pregunta"
            elif lab == "CC":
                # Append a short coherent continuation
                base = expected[:-1] if expected.endswith('.') else expected
                answer = f"{base}, luego sigo jugando."
                rationale = "Responde correctamente y continúa la conversación"
            elif lab == "REP":
                # Repeat the stimulus question verbatim
                q_no_punct = question.strip()
                answer = q_no_punct
                rationale = "Repite la pregunta en lugar de responder"

            error_part = _label_error_part(expected, lab)
            record = {
                "rationale": rationale,
                "label": lab,
                "error_part": error_part,
                "question": question,
                "expected": expected,
                "answer": answer,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate test cases for TEA‑2 LLM services.')
    parser.add_argument('--config', required=True, help='Path to the YAML configuration file.')
    parser.add_argument('--outdir', required=True, help='Output directory for generated JSONL files.')
    parser.add_argument('--seed', type=int, default=None, help='Random seed for reproducibility.')
    parser.add_argument('--no-embeddings', action='store_true', help='Disable embedding-based synonym ranking even if vectors available.')
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    cfg = load_yaml(args.config)
    ensure_outdir(args.outdir)
    service = cfg.get('service')
    # Allow CLI override to disable embedding ranking for rephrasing
    if args.no_embeddings:
        cfg['embedding_synonyms'] = False
    if service == 'rephrasing':
        path = generate_rephrasing(cfg, args.outdir)
        print(f"Generated {service} test cases to {path}")
    elif service == 'evaluation':
        path = generate_evaluation(cfg, args.outdir)
        print(f"Generated {service} test cases to {path}")
    elif service == 'hints':
        path = generate_hints(cfg, args.outdir)
        print(f"Generated {service} test cases to {path}")
    elif service == 'evaluate-labels':
        path = generate_evaluate_labels(cfg, args.outdir)
        print(f"Generated {service} test cases to {path}")
    else:
        raise ValueError(f"Unsupported service type: {service}")


if __name__ == '__main__':
    main()