"""
Web UI for Autism Test Case Generator
====================================

Professional Flask application for managing, visualizing, and regenerating
test cases with health monitoring and interactive analytics.
"""

import json
import os
import subprocess
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional

from flask import Flask, render_template, request, jsonify, send_file, flash, redirect, url_for
import yaml

# Import generator utilities for health checks
import sys
sys.path.append(str(Path(__file__).parent.parent))
try:
    from autism_tc_generator.src.utils import get_backend_info, degrade_grammar, mispronounce, reorder_words
    from autism_tc_generator.src.generate_testcases import load_yaml, build_expected_answer
except ImportError:
    # Fallback for standalone deployment
    get_backend_info = lambda: {"have_spacy": False, "have_pattern": False}
    degrade_grammar = lambda x: x + " [mock]"
    mispronounce = lambda x: x + " [mock]"
    reorder_words = lambda x: x + " [mock]"

# Initialize spaCy for sentence embeddings
try:
    import spacy
    nlp = spacy.load("es_core_news_sm")
    HAVE_SPACY = True
except (ImportError, OSError):
    nlp = None
    HAVE_SPACY = False

app = Flask(__name__)
app.secret_key = 'autism_tc_generator_web_ui_key'

# Configuration
RESULTS_DIR = Path(__file__).parent.parent / 'autism_tc_generator' / 'results'
CONFIG_DIR = Path(__file__).parent.parent / 'autism_tc_generator' / 'config'
GENERATOR_MODULE = 'autism_tc_generator.src.generate_testcases'

# Global state for background tasks
generation_status = {
    'running': False,
    'progress': 0,
    'message': '',
    'output_file': None,
    'start_time': None
}

# Template global functions
@app.template_global()
def get_recent_datasets():
    """Get recent datasets for navigation dropdown."""
    datasets = []
    try:
        for jsonl_file in sorted(RESULTS_DIR.glob('*.jsonl'), key=lambda x: x.stat().st_mtime, reverse=True)[:5]:
            samples = load_jsonl_samples(jsonl_file, limit=10)
            datasets.append({
                'name': jsonl_file.stem,
                'total_samples': len(samples) if samples else 0
            })
    except Exception:
        pass
    return datasets


@app.template_global()
def get_best_transformation_dataset():
    """Get the dataset with the highest transformation success rate."""
    best_dataset = 'N/A'
    best_rate = 0
    
    for jsonl_file in RESULTS_DIR.glob('*.jsonl'):
        dataset_name = jsonl_file.stem
        samples = load_jsonl_samples(jsonl_file, limit=1000)
        
        if not samples:
            continue
            
        successful_transformations = 0
        for sample in samples:
            expected = sample.get('expected', '')
            answer = sample.get('answer', '')
            if expected and answer and expected != answer:
                successful_transformations += 1
        
        rate = (successful_transformations / len(samples)) * 100 if samples else 0
        if rate > best_rate:
            best_rate = rate
            best_dataset = dataset_name
    
    return best_dataset


@app.template_global()
def get_most_diverse_dataset():
    """Get the dataset with the most unique questions."""
    most_diverse = 'N/A'
    max_unique = 0
    
    for jsonl_file in RESULTS_DIR.glob('*.jsonl'):
        dataset_name = jsonl_file.stem
        samples = load_jsonl_samples(jsonl_file, limit=1000)
        
        if not samples:
            continue
            
        questions = set()
        for sample in samples:
            question = sample.get('question', '').lower()
            if question:
                questions.add(question)
        
        unique_count = len(questions)
        if unique_count > max_unique:
            max_unique = unique_count
            most_diverse = dataset_name
    
    return most_diverse


@app.template_global()
def get_similarity_score(text1: str, text2: str) -> float:
    """Template global for similarity calculation."""
    return calculate_embedding_similarity(text1, text2)


@app.template_global()
def get_label_name(label):
    """Get human-readable name for label codes."""
    label_names = {
        'AC': 'Agreement Correct',
        'APC': 'Agreement Partial Correct', 
        'AIM': 'Agreement Incorrect Mispronunciation',
        'AIU': 'Agreement Incorrect Unrelated',
        'AIG': 'Agreement Incorrect Grammar',
        'AIMUG': 'Agreement Incorrect Mixed',
        'AI': 'Agreement Incorrect',
        'SS': 'Subject-Verb Agreement',
        'CC': 'Constituent Count',
        'REP': 'Repetition Error'
    }
    return label_names.get(label, label)


@app.template_global()
def get_label_color(label):
    """Get Bootstrap color class for label badges."""
    label_colors = {
        'AC': 'success',
        'APC': 'warning', 
        'AIM': 'danger',
        'AIU': 'danger',
        'AIG': 'danger',
        'AIMUG': 'danger',
        'AI': 'danger',
        'SS': 'info',
        'CC': 'secondary',
        'REP': 'primary'
    }
    return label_colors.get(label, 'secondary')


def load_jsonl_samples(file_path: Path, limit: int = 1000) -> List[Dict]:
    """Load JSONL samples with optional limit for performance."""
    if not file_path.exists():
        return []
    
    samples = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i >= limit:
                    break
                try:
                    samples.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except Exception:
        pass
    return samples


def get_dataset_stats(samples: List[Dict]) -> Dict[str, Any]:
    """Compute statistics for visualization."""
    if not samples:
        return {}
    
    stats = {
        'total_samples': len(samples),
        'service_types': Counter(),
        'label_distribution': Counter(),
        'error_distribution': Counter(),
        'hint_levels': Counter(),
        'question_types': defaultdict(int),
        'avg_length': 0
    }
    
    lengths = []
    for sample in samples:
        # Service types
        service = sample.get('service', 'unknown')
        stats['service_types'][service] += 1
        
        # Labels (for evaluate-labels)
        if 'label' in sample:
            stats['label_distribution'][sample['label']] += 1
        
        # Errors (for evaluation)
        if 'errors' in sample:
            for error in sample['errors']:
                stats['error_distribution'][error.get('type', 'unknown')] += 1
        
        # Hint levels
        if 'hint_level' in sample:
            stats['hint_levels'][sample['hint_level']] += 1
        
        # Question analysis
        question = sample.get('question', '')
        if question.startswith('¿Dónde'):
            stats['question_types']['location'] += 1
        elif question.startswith('¿De qué color'):
            stats['question_types']['color'] += 1
        elif question.startswith('¿Cómo te llamas'):
            stats['question_types']['name'] += 1
        elif question.startswith('¿Cuántos'):
            stats['question_types']['count'] += 1
        elif question.startswith('¿Qué'):
            if 'quieres' in question:
                stats['question_types']['want'] += 1
            elif 'gusta' in question:
                stats['question_types']['like'] += 1
            elif 'tienes' in question:
                stats['question_types']['have'] += 1
        
        # Length analysis
        text = sample.get('answer', sample.get('student_answer', sample.get('sentence', '')))
        if text:
            lengths.append(len(text.split()))
    
    if lengths:
        stats['avg_length'] = sum(lengths) / len(lengths)
    
    return stats


@app.route('/')
def dashboard():
    """Main dashboard with overview and visualizations."""
    # Load available datasets
    datasets = []
    for jsonl_file in RESULTS_DIR.glob('*.jsonl'):
        samples = load_jsonl_samples(jsonl_file, limit=100)  # Quick preview
        stats = get_dataset_stats(samples)
        datasets.append({
            'name': jsonl_file.stem,
            'file': jsonl_file.name,
            'size': jsonl_file.stat().st_size if jsonl_file.exists() else 0,
            'modified': datetime.fromtimestamp(jsonl_file.stat().st_mtime).strftime('%Y-%m-%d %H:%M') if jsonl_file.exists() else 'N/A',
            'total_samples': stats.get('total_samples', 0),
            'service': list(stats.get('service_types', {}).keys())[0] if stats.get('service_types') else 'unknown'
        })
    
    # Backend health
    backend = get_backend_info()
    
    return render_template('dashboard.html', datasets=datasets, backend=backend)


@app.route('/api/dataset/<dataset_name>/stats')
def dataset_stats(dataset_name: str):
    """API endpoint for detailed dataset statistics."""
    file_path = RESULTS_DIR / f"{dataset_name}.jsonl"
    samples = load_jsonl_samples(file_path)
    stats = get_dataset_stats(samples)
    return jsonify(stats)


@app.route('/samples/<dataset_name>')
def samples_view(dataset_name: str):
    """Sample browser with filtering and pagination."""
    file_path = RESULTS_DIR / f"{dataset_name}.jsonl"
    
    # Get filter parameters
    label_filter = request.args.get('label', '')
    service_filter = request.args.get('service', '')
    search_query = request.args.get('q', '')
    sort_by = request.args.get('sort', 'default')  # Add sort parameter
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 50))
    
    # Load and filter samples
    all_samples = load_jsonl_samples(file_path, limit=10000)
    filtered_samples = []
    
    for sample in all_samples:
        # Apply filters
        if label_filter and sample.get('label', '') != label_filter:
            continue
        if service_filter and sample.get('service', '') != service_filter:
            continue
        if search_query:
            searchable_text = ' '.join([
                sample.get('question', ''),
                sample.get('answer', ''),
                sample.get('expected', ''),
                sample.get('rationale', '')
            ]).lower()
            if search_query.lower() not in searchable_text:
                continue
        
        filtered_samples.append(sample)
    
    # Apply sorting
    if sort_by == 'similarity':
        filtered_samples = sort_samples_by_similarity(filtered_samples)
    # Default sorting is by original order (no change needed)
    
    # Pagination
    total = len(filtered_samples)
    start = (page - 1) * per_page
    end = start + per_page
    page_samples = filtered_samples[start:end]
    
    # Available filter options
    all_labels = sorted(set(s.get('label', '') for s in all_samples if s.get('label')))
    all_services = sorted(set(s.get('service', '') for s in all_samples if s.get('service')))
    
    pagination = {
        'page': page,
        'per_page': per_page,
        'total': total,
        'pages': (total + per_page - 1) // per_page,
        'has_prev': page > 1,
        'has_next': page * per_page < total,
        'prev_num': page - 1 if page > 1 else None,
        'next_num': page + 1 if page * per_page < total else None
    }
    
    return render_template('samples.html',
                         dataset_name=dataset_name,
                         samples=page_samples,
                         pagination=pagination,
                         filters={
                             'label': label_filter,
                             'service': service_filter,
                             'search': search_query,
                             'sort': sort_by
                         },
                         available_labels=all_labels,
                         available_services=all_services,
                         have_spacy=HAVE_SPACY)


@app.route('/sample/<dataset_name>/<int:sample_id>')
def sample_detail(dataset_name: str, sample_id: int):
    """Detailed view of a single sample with analysis."""
    file_path = RESULTS_DIR / f"{dataset_name}.jsonl"
    samples = load_jsonl_samples(file_path)
    
    # Find sample by ID or index
    sample = None
    for s in samples:
        if s.get('id') == sample_id:
            sample = s
            break
    
    if not sample and 0 <= sample_id - 1 < len(samples):
        sample = samples[sample_id - 1]  # Fallback to index
    
    if not sample:
        flash(f'Sample {sample_id} not found in {dataset_name}', 'error')
        return redirect(url_for('samples_view', dataset_name=dataset_name))
    
    # Analysis and transformations
    analysis = {}
    if sample.get('service') == 'evaluate-labels':
        analysis = analyze_label_sample(sample)
    
    return render_template('sample_detail.html',
                         dataset_name=dataset_name,
                         sample=sample,
                         analysis=analysis)


def analyze_label_sample(sample: Dict) -> Dict:
    """Analyze a label-based sample showing transformations."""
    expected = sample.get('expected', '')
    answer = sample.get('answer', '')
    label = sample.get('label', '')
    
    analysis = {
        'transformations': [],
        'metrics': {},
        'explanation': ''
    }
    
    if expected and answer and expected != answer:
        # Demonstrate what transformations might have been applied
        if label == 'AIM':
            # Show mispronunciation
            demo_mispronounced = mispronounce(expected) if 'mispronounce' in globals() else expected + ' [mocked]'
            analysis['transformations'].append({
                'type': 'Mispronunciation',
                'before': expected,
                'after': demo_mispronounced,
                'actual': answer
            })
        elif label == 'AIG':
            # Show grammar degradation
            demo_grammar = degrade_grammar(expected) if 'degrade_grammar' in globals() else expected + ' [mocked]'
            analysis['transformations'].append({
                'type': 'Grammar Error',
                'before': expected,
                'after': demo_grammar,
                'actual': answer
            })
        elif label == 'AIU':
            # Show word reordering
            demo_reordered = reorder_words(expected) if 'reorder_words' in globals() else expected + ' [mocked]'
            analysis['transformations'].append({
                'type': 'Word Reordering',
                'before': expected,
                'after': demo_reordered,
                'actual': answer
            })
        
        # Basic metrics
        analysis['metrics'] = {
            'word_count_change': len(answer.split()) - len(expected.split()),
            'character_change': len(answer) - len(expected),
            'similarity': calculate_simple_similarity(expected, answer)
        }
    
    return analysis


def calculate_simple_similarity(text1: str, text2: str) -> float:
    """Simple word-overlap similarity."""
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    if not words1 and not words2:
        return 1.0
    if not words1 or not words2:
        return 0.0
    intersection = len(words1 & words2)
    union = len(words1 | words2)
    return intersection / union if union > 0 else 0.0


def get_sentence_embedding(text: str) -> Optional[List[float]]:
    """Get sentence embedding using spaCy."""
    if not HAVE_SPACY or not nlp:
        return None
    
    try:
        doc = nlp(text)
        return doc.vector.tolist() if doc.vector.any() else None
    except Exception:
        return None


def calculate_embedding_similarity(text1: str, text2: str) -> float:
    """Calculate cosine similarity between sentence embeddings."""
    if not HAVE_SPACY or not nlp:
        return calculate_simple_similarity(text1, text2)
    
    emb1 = get_sentence_embedding(text1)
    emb2 = get_sentence_embedding(text2)
    
    if not emb1 or not emb2:
        return calculate_simple_similarity(text1, text2)
    
    try:
        import numpy as np
        vec1 = np.array(emb1)
        vec2 = np.array(emb2)
        
        # Cosine similarity
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    except ImportError:
        return calculate_simple_similarity(text1, text2)


def sort_samples_by_similarity(samples: List[Dict], reference_text: str = None) -> List[Dict]:
    """Sort samples by similarity to reference text or cluster similar samples together."""
    if not samples:
        return samples
    
    if not reference_text:
        # If no reference text, use the first sample as reference
        reference_text = samples[0].get('question', samples[0].get('answer', ''))
    
    # Calculate similarities
    similarities = []
    for i, sample in enumerate(samples):
        text = sample.get('question', sample.get('answer', ''))
        similarity = calculate_embedding_similarity(reference_text, text)
        similarities.append((i, similarity, sample))
    
    # Sort by similarity (highest first)
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    return [item[2] for item in similarities]


@app.route('/health')
def health_check():
    """System health and backend status."""
    backend = get_backend_info()
    
    # Test transformations
    test_sentence = "El libro está en la mesa."
    tests = {}
    
    try:
        tests['grammar'] = {
            'input': test_sentence,
            'output': degrade_grammar(test_sentence),
            'status': 'ok'
        }
    except Exception as e:
        tests['grammar'] = {'status': 'error', 'error': str(e)}
    
    try:
        tests['mispronunciation'] = {
            'input': test_sentence,
            'output': mispronounce(test_sentence),
            'status': 'ok'
        }
    except Exception as e:
        tests['mispronunciation'] = {'status': 'error', 'error': str(e)}
    
    try:
        tests['reordering'] = {
            'input': test_sentence,
            'output': reorder_words(test_sentence),
            'status': 'ok'
        }
    except Exception as e:
        tests['reordering'] = {'status': 'error', 'error': str(e)}
    
    # File system checks
    file_checks = {
        'results_dir': RESULTS_DIR.exists(),
        'config_dir': CONFIG_DIR.exists(),
        'generator_module': True  # We imported it
    }
    
    return render_template('health.html', 
                         backend=backend, 
                         tests=tests, 
                         file_checks=file_checks)


@app.route('/generate')
def generate_form():
    """Form for regenerating test cases."""
    # List available configs
    configs = []
    for config_file in CONFIG_DIR.glob('*.yaml'):
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                config_data = yaml.safe_load(f)
                configs.append({
                    'name': config_file.stem,
                    'file': config_file.name,
                    'service': config_data.get('service', 'unknown'),
                    'counts': config_data.get('counts', 0)
                })
        except Exception:
            pass
    
    return render_template('generate.html', configs=configs, status=generation_status)


@app.route('/api/generate', methods=['POST'])
def start_generation():
    """Start background test case generation."""
    global generation_status
    
    if generation_status['running']:
        return jsonify({'error': 'Generation already in progress'}), 400
    
    config_name = request.json.get('config')
    seed = request.json.get('seed', 42)
    
    if not config_name:
        return jsonify({'error': 'Config name required'}), 400
    
    config_path = CONFIG_DIR / f"{config_name}.yaml"
    if not config_path.exists():
        return jsonify({'error': 'Config file not found'}), 404
    
    # Start background generation
    def run_generation():
        global generation_status
        generation_status.update({
            'running': True,
            'progress': 0,
            'message': 'Starting generation...',
            'output_file': None,
            'start_time': time.time()
        })
        
        try:
            # Run the generator
            cmd = [
                'python', '-m', GENERATOR_MODULE,
                '--config', str(config_path),
                '--outdir', str(RESULTS_DIR),
                '--seed', str(seed)
            ]
            
            generation_status['message'] = 'Running generator...'
            generation_status['progress'] = 50
            
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=Path(__file__).parent.parent)
            
            if result.returncode == 0:
                # Extract output file from stdout
                output_lines = result.stdout.strip().split('\n')
                for line in output_lines:
                    if 'Generated' in line and 'test cases to' in line:
                        # Extract file path
                        file_path = line.split('to ')[-1].strip()
                        generation_status['output_file'] = Path(file_path).name
                        break
                
                generation_status.update({
                    'progress': 100,
                    'message': 'Generation completed successfully!',
                    'running': False
                })
            else:
                generation_status.update({
                    'progress': 0,
                    'message': f'Generation failed: {result.stderr}',
                    'running': False
                })
        
        except Exception as e:
            generation_status.update({
                'progress': 0,
                'message': f'Generation error: {str(e)}',
                'running': False
            })
    
    thread = threading.Thread(target=run_generation)
    thread.start()
    
    return jsonify({'message': 'Generation started'})


@app.route('/api/generation-status')
def get_generation_status():
    """Get current generation status."""
    return jsonify(generation_status)


@app.route('/api/system-status')
def system_status():
    """API endpoint for system status checks."""
    try:
        backend = get_backend_info()
        
        # Check if generation is running
        if generation_status['running']:
            return jsonify({
                'status': 'warning',
                'message': 'Generation in progress'
            })
        
        # Check backend health
        if not backend.get('have_spacy') and not backend.get('have_pattern'):
            return jsonify({
                'status': 'warning',
                'message': 'Basic mode only'
            })
        
        return jsonify({
            'status': 'ok',
            'message': 'System ready'
        })
    
    except Exception:
        return jsonify({
            'status': 'error',
            'message': 'System error'
        })


@app.route('/api/dataset/<dataset_name>/export')
def export_dataset(dataset_name: str):
    """API endpoint to export dataset in different formats."""
    format_type = request.args.get('format', 'json')
    limit = int(request.args.get('limit', 1000))
    
    file_path = RESULTS_DIR / f"{dataset_name}.jsonl"
    samples = load_jsonl_samples(file_path, limit=limit)
    
    if not samples:
        return jsonify({'error': 'Dataset not found or empty'}), 404
    
    if format_type == 'csv':
        # Convert to CSV format
        csv_data = []
        for sample in samples:
            csv_row = {
                'id': sample.get('id', ''),
                'service': sample.get('service', ''),
                'label': sample.get('label', ''),
                'question': sample.get('question', ''),
                'answer': sample.get('answer', ''),
                'expected': sample.get('expected', ''),
                'rationale': sample.get('rationale', ''),
                'hint_level': sample.get('hint_level', ''),
                'transformation_type': sample.get('transformation_type', '')
            }
            csv_data.append(csv_row)
        
        return jsonify(csv_data)
    
    return jsonify(samples)


@app.route('/api/compare-datasets')
def compare_datasets():
    """API endpoint to compare multiple datasets."""
    dataset_names = request.args.getlist('datasets')
    
    if len(dataset_names) < 2:
        return jsonify({'error': 'At least 2 datasets required for comparison'}), 400
    
    comparison = {}
    
    for dataset_name in dataset_names:
        file_path = RESULTS_DIR / f"{dataset_name}.jsonl"
        samples = load_jsonl_samples(file_path, limit=1000)
        stats = get_dataset_stats(samples)
        
        comparison[dataset_name] = {
            'total_samples': stats.get('total_samples', 0),
            'label_distribution': dict(stats.get('label_distribution', {})),
            'service_types': dict(stats.get('service_types', {})),
            'avg_length': stats.get('avg_length', 0)
        }
    
    return jsonify(comparison)


@app.route('/samples/all')
def samples_global_search():
    """Global search across all datasets."""
    search_query = request.args.get('q', '')
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 50))
    
    if not search_query:
        flash('Please provide a search query', 'warning')
        return redirect(url_for('dashboard'))
    
    # Search across all datasets
    all_results = []
    
    for jsonl_file in RESULTS_DIR.glob('*.jsonl'):
        dataset_name = jsonl_file.stem
        samples = load_jsonl_samples(jsonl_file, limit=2000)
        
        for i, sample in enumerate(samples):
            searchable_text = ' '.join([
                sample.get('question', ''),
                sample.get('answer', ''),
                sample.get('expected', ''),
                sample.get('rationale', ''),
                sample.get('label', '')
            ]).lower()
            
            if search_query.lower() in searchable_text:
                sample['_dataset'] = dataset_name
                sample['_index'] = i
                all_results.append(sample)
    
    # Pagination
    total = len(all_results)
    start = (page - 1) * per_page
    end = start + per_page
    page_results = all_results[start:end]
    
    pagination = {
        'page': page,
        'per_page': per_page,
        'total': total,
        'pages': (total + per_page - 1) // per_page,
        'has_prev': page > 1,
        'has_next': page * per_page < total,
        'prev_num': page - 1 if page > 1 else None,
        'next_num': page + 1 if page * per_page < total else None
    }
    
    return render_template('global_search.html',
                         query=search_query,
                         results=page_results,
                         pagination=pagination)


@app.route('/analytics/<dataset_name>')
def dataset_analytics(dataset_name: str):
    """Detailed analytics for a specific dataset."""
    file_path = RESULTS_DIR / f"{dataset_name}.jsonl"
    
    if not file_path.exists():
        flash(f'Dataset {dataset_name} not found', 'error')
        return redirect(url_for('analytics_dashboard'))
    
    # Load dataset samples
    samples = load_jsonl_samples(file_path, limit=10000)
    stats = get_dataset_stats(samples)
    
    # Get all available datasets for navigation
    all_datasets = []
    for jsonl_file in RESULTS_DIR.glob('*.jsonl'):
        ds_name = jsonl_file.stem
        ds_samples = load_jsonl_samples(jsonl_file, limit=100)
        ds_stats = get_dataset_stats(ds_samples)
        all_datasets.append({
            'name': ds_name,
            'total_samples': ds_stats.get('total_samples', 0),
            'service': list(ds_stats.get('service_types', {}).keys())[0] if ds_stats.get('service_types') else 'unknown',
            'active': ds_name == dataset_name
        })
    
    # Compute detailed analytics for this dataset
    analytics = {
        'dataset_name': dataset_name,
        'total_samples': len(samples),
        'stats': stats,
        'label_distribution': dict(stats.get('label_distribution', {})),
        'error_distribution': dict(stats.get('error_distribution', {})),
        'hint_distribution': dict(stats.get('hint_levels', {})),
        'question_types': dict(stats.get('question_types', {})),
        'service_types': dict(stats.get('service_types', {})),
        'quality_metrics': {
            'avg_question_length': sum(len(s.get('question', '').split()) for s in samples) / len(samples) if samples else 0,
            'avg_answer_length': sum(len(s.get('answer', s.get('student_answer', '')).split()) for s in samples) / len(samples) if samples else 0,
            'unique_questions': len(set(s.get('question', '').lower() for s in samples if s.get('question'))),
            'transformation_rate': len([s for s in samples if s.get('expected') and s.get('answer') and s.get('expected') != s.get('answer')]) / len(samples) * 100 if samples else 0
        }
    }
    
    # Sample quality analysis
    quality_samples = samples[:100]  # Analyze first 100 samples for performance
    analytics['sample_analysis'] = analyze_sample_quality(quality_samples)
    
    return render_template('dataset_analytics.html', 
                         analytics=analytics, 
                         all_datasets=all_datasets,
                         samples=samples[:50])  # Show first 50 samples for quick inspection


def analyze_sample_quality(samples):
    """Analyze sample quality and characteristics."""
    analysis = {
        'total_samples': len(samples),
        'with_questions': len([s for s in samples if s.get('question')]),
        'with_answers': len([s for s in samples if s.get('answer') or s.get('student_answer')]),
        'with_expected': len([s for s in samples if s.get('expected')]),
        'with_labels': len([s for s in samples if s.get('label')]),
        'with_errors': len([s for s in samples if s.get('errors')]),
        'with_hints': len([s for s in samples if s.get('hint_level') is not None]),
        'transformations': []
    }
    
    # Analyze transformations
    for sample in samples[:20]:  # Analyze first 20 samples in detail
        expected = sample.get('expected', '')
        answer = sample.get('answer', sample.get('student_answer', ''))
        
        if expected and answer and expected != answer:
            transformation = {
                'question': sample.get('question', ''),
                'expected': expected,
                'answer': answer,
                'label': sample.get('label', ''),
                'similarity': calculate_simple_similarity(expected, answer),
                'word_diff': len(answer.split()) - len(expected.split()),
                'char_diff': len(answer) - len(expected)
            }
            analysis['transformations'].append(transformation)
    
    return analysis


@app.route('/analytics')
def analytics_dashboard():
    """Advanced analytics dashboard."""
    # Load all datasets for comprehensive analysis
    all_datasets = {}
    dataset_stats = {}
    
    for jsonl_file in RESULTS_DIR.glob('*.jsonl'):
        dataset_name = jsonl_file.stem
        samples = load_jsonl_samples(jsonl_file, limit=5000)
        stats = get_dataset_stats(samples)
        
        all_datasets[dataset_name] = samples
        dataset_stats[dataset_name] = stats
    
    # Compute cross-dataset analytics
    analytics = {
        'total_datasets': len(all_datasets),
        'total_samples': sum(stats.get('total_samples', 0) for stats in dataset_stats.values()),
        'label_trends': analyze_label_trends(dataset_stats),
        'quality_metrics': analyze_quality_metrics(all_datasets),
        'service_comparison': analyze_service_comparison(dataset_stats)
    }
    
    return render_template('analytics.html', analytics=analytics, dataset_stats=dataset_stats)


def analyze_label_trends(dataset_stats):
    """Analyze label distribution trends across datasets."""
    all_labels = set()
    for stats in dataset_stats.values():
        all_labels.update(stats.get('label_distribution', {}).keys())
    
    trends = {}
    for label in all_labels:
        trends[label] = []
        for dataset_name, stats in dataset_stats.items():
            count = stats.get('label_distribution', {}).get(label, 0)
            total = stats.get('total_samples', 1)
            percentage = (count / total) * 100 if total > 0 else 0
            trends[label].append({
                'dataset': dataset_name,
                'count': count,
                'percentage': percentage
            })
    
    return trends


def analyze_quality_metrics(all_datasets):
    """Analyze quality metrics across datasets."""
    metrics = {
        'avg_question_length': {},
        'avg_answer_length': {},
        'transformation_success_rate': {},
        'unique_questions': {}
    }
    
    for dataset_name, samples in all_datasets.items():
        if not samples:
            continue
            
        question_lengths = []
        answer_lengths = []
        questions = set()
        successful_transformations = 0
        
        for sample in samples:
            question = sample.get('question', '')
            answer = sample.get('answer', '')
            expected = sample.get('expected', '')
            
            question_lengths.append(len(question.split()))
            answer_lengths.append(len(answer.split()))
            questions.add(question.lower())
            
            # Count successful transformations
            if expected and answer and expected != answer:
                successful_transformations += 1
        
        metrics['avg_question_length'][dataset_name] = sum(question_lengths) / len(question_lengths) if question_lengths else 0
        metrics['avg_answer_length'][dataset_name] = sum(answer_lengths) / len(answer_lengths) if answer_lengths else 0
        metrics['transformation_success_rate'][dataset_name] = (successful_transformations / len(samples)) * 100 if samples else 0
        metrics['unique_questions'][dataset_name] = len(questions)
    
    return metrics


def analyze_service_comparison(dataset_stats):
    """Compare service types across datasets."""
    services = {}
    
    for dataset_name, stats in dataset_stats.items():
        for service, count in stats.get('service_types', {}).items():
            if service not in services:
                services[service] = {}
            services[service][dataset_name] = count
    
    return services


@app.route('/download/<filename>')
def download_file(filename: str):
    """Download generated files."""
    file_path = RESULTS_DIR / filename
    if not file_path.exists():
        flash('File not found', 'error')
        return redirect(url_for('dashboard'))
    
    return send_file(file_path, as_attachment=True)


if __name__ == '__main__':
    # Ensure directories exist
    RESULTS_DIR.mkdir(exist_ok=True)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
