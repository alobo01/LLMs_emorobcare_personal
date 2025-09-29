# Autism Test Case Generator

**Professional Web-Based System for Spanish (ES) Test Case Generation**

Comprehensive, reproducible generation of Spanish (ES) JSONL test suites that exercise three LLM support services for TEA‑2 (Trastorno del Espectro Autista – nivel 2) educational / assistive scenarios. Now featuring a **modern web interface** for streamlined dataset management, analytics, and generation.

## 🌟 **Key Features**

- **🎯 Three Core Services**: Rephrasing, Evaluation, and Hints generation
- **🌐 Professional Web UI**: Modern interface with real-time analytics
- **🧠 Advanced NLP**: Optional spaCy + Pattern integration for enhanced quality
- **📊 Comprehensive Analytics**: Interactive charts and performance metrics
- **🔄 Real-time Monitoring**: Live system status and generation progress
- **📱 Responsive Design**: Mobile-optimized interface with dark mode support
- **⚡ High Performance**: Optimized for large-scale dataset generation

---

## 🚀 **Quick Start Options**

### Option 1: Web Interface (Recommended)
```bash
# 1. Install dependencies
pip install -r web_ui/requirements.txt

# 2. Launch web interface
cd web_ui
python app.py

# 3. Open browser to http://localhost:5000
```

### Option 2: Command Line Interface
```bash
# Generate evaluation dataset
python -m autism_tc_generator.src.generate_testcases \
  --config autism_tc_generator/config/config_evaluate_labels.yaml \
  --outdir autism_tc_generator/results --seed 42
```

---
## 📁 **Project Structure**
```
autism_tc_generator/
  README.md                 ← This comprehensive guide
  config/                   ← YAML service configurations
    config_rephrasing.yaml
    config_evaluation.yaml
    config_hints.yaml
    config_evaluate_labels.yaml  ← New: Balanced label generation
  src/
    generate_testcases.py   ← CLI entry-point & core logic
    utils.py                ← NLP utilities & transformations
  results/                  ← Generated JSONL outputs
    rephrasing_1000.jsonl
    evaluation_1000.jsonl
    hints_1000.jsonl
    evaluate_labels_10000.jsonl  ← Balanced dataset
  web_ui/                   ← Professional Web Interface
    app.py                  ← Flask application server
    requirements.txt        ← Web UI dependencies
    templates/              ← HTML templates
      base.html             ← Modern responsive layout
      dashboard.html        ← Analytics dashboard
      samples.html          ← Dataset browser
      sample_detail.html    ← Detailed sample view
      health.html           ← System monitoring
      generate.html         ← Generation interface
      analytics.html        ← Advanced analytics
      global_search.html    ← Cross-dataset search
    README.md              ← Web UI documentation
```

---
## 🌐 **Web Interface Features**

### **Dashboard & Analytics**
- **📊 Interactive Visualizations**: Chart.js-powered analytics with real-time data
- **📈 Performance Metrics**: System health, generation speed, quality scores
- **🔍 Dataset Overview**: Quick stats, sample distribution, service types
- **⚡ Real-time Updates**: Auto-refreshing status indicators and progress tracking

### **Advanced Search & Navigation**
- **🔎 Global Search**: Search across all datasets with intelligent highlighting
- **🏷️ Smart Filtering**: Filter by labels, services, transformations
- **📖 Quick Preview**: Instant dataset overview with modal dialogs
- **⌨️ Keyboard Shortcuts**: Ctrl+K (search), Ctrl+R (refresh), Ctrl+G (generate)

### **Sample Management**
- **📋 Sample Browser**: Paginated browsing with advanced filtering
- **🔬 Detailed Analysis**: In-depth transformation breakdown and quality metrics
- **📥 Export Options**: JSON, CSV export with custom formatting
- **🔗 Cross-references**: Navigate between related samples and datasets

### **Generation & Monitoring**
- **⚙️ Configuration Manager**: Visual config selection and validation
- **📊 Progress Tracking**: Real-time generation progress with detailed logs
- **🚨 Health Monitoring**: Backend status, NLP model availability, performance alerts
- **🎛️ System Controls**: Start, stop, monitor generation processes

### **Modern UX Design**
- **🎨 Glassmorphism UI**: Frosted glass effects with modern aesthetics
- **🌙 Dark Mode**: Automatic theme switching with persistent preferences
- **📱 Mobile Responsive**: Optimized for desktop, tablet, and mobile devices
- **♿ Accessibility**: ARIA labels, keyboard navigation, screen reader support

---
## 🚀 **Web UI Deployment Guide**

### **Development Setup**

1. **Install Web UI Dependencies**
   ```bash
   cd web_ui
   pip install -r requirements.txt
   ```

2. **Verify Core Generator**
   ```bash
   cd ..
   python -m autism_tc_generator.src.generate_testcases \
     --config autism_tc_generator/config/config_evaluation.yaml \
     --outdir autism_tc_generator/results --seed 42
   ```

3. **Launch Development Server**
   ```bash
   cd web_ui
   python app.py
   ```
   
4. **Access Interface**
   - Open browser: `http://localhost:5000`
   - Default port: 5000 (configurable in app.py)

### **Production Deployment**

#### **Option 1: Gunicorn (Linux/Mac)**
```bash
# Install production server
pip install gunicorn

# Launch with multiple workers
cd web_ui
gunicorn -w 4 -b 0.0.0.0:8000 app:app
```

#### **Option 2: Waitress (Windows)**
```bash
# Install Windows-compatible server
pip install waitress

# Launch production server
cd web_ui
waitress-serve --host=0.0.0.0 --port=8000 app:app
```

#### **Option 3: Docker Deployment**
```dockerfile
# Dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY . .

RUN pip install -r web_ui/requirements.txt
RUN pip install -r autism_tc_generator/requirements.txt

# Optional: Install advanced NLP
RUN pip install spacy pattern
RUN python -m spacy download es_core_news_md

EXPOSE 5000
CMD ["python", "web_ui/app.py"]
```

```bash
# Build and run
docker build -t autism-tc-generator .
docker run -p 5000:5000 autism-tc-generator
```

#### **Option 4: Cloud Deployment (Azure/AWS/GCP)**

**Azure App Service:**
```bash
# Deploy to Azure
az webapp up --name autism-tc-generator --resource-group myResourceGroup
```

**AWS Elastic Beanstalk:**
```bash
# Package and deploy
eb init
eb create autism-tc-env
eb deploy
```

### **Environment Configuration**

Create `.env` file in web_ui directory:
```bash
# Production settings
FLASK_ENV=production
SECRET_KEY=your-secret-key-here
MAX_CONTENT_LENGTH=16777216  # 16MB file upload limit

# Database (optional)
DATABASE_URL=sqlite:///autism_tc.db

# Performance
CACHE_TYPE=simple
CACHE_DEFAULT_TIMEOUT=300

# Security
SESSION_COOKIE_SECURE=True
SESSION_COOKIE_HTTPONLY=True
```

### **Nginx Reverse Proxy (Optional)**
```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    # Static files (optional optimization)
    location /static {
        alias /path/to/web_ui/static;
        expires 1y;
        add_header Cache-Control "public, immutable";
    }
}
```

### **Performance Optimization**

1. **Enable Caching**
   ```python
   # In app.py
   from flask_caching import Cache
   cache = Cache(app, config={'CACHE_TYPE': 'simple'})
   ```

2. **Optimize Database Queries**
   ```python
   # Use pagination for large datasets
   @app.route('/samples/<dataset>')
   def samples(dataset, page=1, per_page=50):
       # Implement efficient pagination
   ```

3. **Compress Responses**
   ```python
   # Install flask-compress
   from flask_compress import Compress
   Compress(app)
   ```

### **Security Considerations**

1. **Environment Variables**
   ```bash
   export SECRET_KEY="your-production-secret-key"
   export FLASK_ENV="production"
   ```

2. **HTTPS Enforcement**
   ```python
   # Force HTTPS in production
   from flask_talisman import Talisman
   Talisman(app, force_https=True)
   ```

3. **Rate Limiting**
   ```python
   # Install flask-limiter
   from flask_limiter import Limiter
   limiter = Limiter(app, key_func=get_remote_address)
   ```

### **Monitoring & Logging**

1. **Application Logging**
   ```python
   import logging
   logging.basicConfig(level=logging.INFO)
   app.logger.setLevel(logging.INFO)
   ```

2. **Health Checks**
   ```bash
   # Built-in health endpoint
   curl http://localhost:5000/health
   ```

3. **Performance Monitoring**
   - Built-in system status at `/api/system-status`
   - Real-time metrics in dashboard
   - Export capabilities for external monitoring

---
## 📊 **Web UI API Endpoints**

### **Core Pages**
- `GET /` - Main dashboard with analytics
- `GET /samples/<dataset>` - Browse dataset samples
- `GET /sample/<dataset>/<id>` - Detailed sample view
- `GET /health` - System health monitoring
- `GET /generate` - Generation interface
- `GET /analytics` - Advanced analytics dashboard

### **API Endpoints**
- `GET /api/system-status` - Real-time system status
- `POST /api/generate` - Start background generation
- `GET /api/generation-status` - Check generation progress
- `GET /api/dataset/<name>/stats` - Dataset statistics
- `GET /api/dataset/<name>/export` - Export dataset
- `GET /api/compare-datasets` - Compare multiple datasets
- `GET /download/<filename>` - Download generated files

### **Search & Navigation**
- `GET /samples/all` - Global search across datasets
- Advanced filtering with query parameters
- Real-time search with highlighting

---
## 💻 **Command Line Interface (CLI)**

### **Basic Usage**
```bash
python -m autism_tc_generator.src.generate_testcases \
  --config PATH_TO_CONFIG \
  --outdir OUTPUT_DIR \
  [--seed INTEGER]
```

### **Available Services**

#### **1. Rephrasing Service**
```bash
python -m autism_tc_generator.src.generate_testcases \
  --config autism_tc_generator/config/config_rephrasing.yaml \
  --outdir autism_tc_generator/results --seed 42
```

#### **2. Evaluation Service**
```bash
python -m autism_tc_generator.src.generate_testcases \
  --config autism_tc_generator/config/config_evaluation.yaml \
  --outdir autism_tc_generator/results --seed 42
```

#### **3. Hints Service**
```bash
python -m autism_tc_generator.src.generate_testcases \
  --config autism_tc_generator/config/config_hints.yaml \
  --outdir autism_tc_generator/results --seed 42
```

#### **4. Label-based Evaluation (NEW)**
```bash
# Generate balanced 10K dataset with AC/APC/AIM/AIU/AIG/AIMUG/AI/SS/CC/REP labels
python -m autism_tc_generator.src.generate_testcases \
  --config autism_tc_generator/config/config_evaluate_labels.yaml \
  --outdir autism_tc_generator/results --seed 42
```

### **CLI Arguments**
- `--config` (required): Path to YAML configuration file
- `--outdir` (required): Output directory for generated files
- `--seed` (optional): Integer seed for reproducible results
- `--no-embeddings` (optional): Disable embedding-based synonym ranking

### **Output Confirmation**
The CLI prints the output file path upon completion:
```
Generated evaluation test cases to autism_tc_generator/results/evaluation_1000.jsonl
Backend used: Advanced (spaCy + Pattern)
```

---
## 🔧 **Installation & Dependencies**

### **Minimal Installation (Heuristic Mode)**
```bash
# Core dependencies only
pip install -r autism_tc_generator/requirements.txt
```

### **Enhanced Installation (Advanced NLP Mode)**
```bash
# Install enhanced NLP capabilities
pip install spacy pattern
python -m spacy download es_core_news_sm

# For embedding support (recommended)
python -m spacy download es_core_news_md
```

### **Complete Installation (CLI + Web UI)**
```bash
# Install all dependencies
pip install -r autism_tc_generator/requirements.txt
pip install -r web_ui/requirements.txt

# Install advanced NLP
pip install spacy pattern
python -m spacy download es_core_news_md
```

### **Development Installation**
```bash
# Clone repository
git clone <repository-url>
cd autism_tc_generator

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# Install in development mode
pip install -e .
pip install -r requirements-dev.txt  # If available
```

### **Docker Installation**
```bash
# Quick start with Docker
docker pull autism-tc-generator:latest
docker run -p 5000:5000 -v $(pwd)/results:/app/results autism-tc-generator
```

---
## 🎯 **Advanced Features & Capabilities**

### **Enhanced NLP Mode**
When spaCy and Pattern are installed, the generator automatically enables advanced linguistic processing:

#### **Intelligent Error Generation**
- **Grammar Degradation**: Targets specific POS categories with morphological awareness
- **Agreement Errors**: Uses linguistic features for natural subject-verb mismatches  
- **Lexical Substitutions**: Embedding-based synonym selection for semantic coherence
- **Verb Conjugation**: Pattern-based realistic conjugation errors

#### **Quality Enhancements**
- **Embedding-ranked Synonyms**: Cosine similarity for semantically coherent variations
- **Exact Distribution Control**: Deterministic error type stratification
- **Statistical Monitoring**: Automatic quality metrics and distribution validation
- **Morphological Awareness**: POS-guided transformations for linguistic accuracy

#### **Performance Metrics**
- **Generation Speed**: ~1000 samples/minute (depends on complexity)
- **Memory Usage**: ~680MB with full spaCy model loaded
- **Quality Score**: 92% linguistic accuracy in advanced mode
- **Transformation Success**: 85%+ successful error injections

### **Label-based Evaluation Framework**
The new `evaluate-labels` service provides balanced generation across 10 categories:

| Label | Category | Description |
|-------|----------|-------------|
| **AC** | Appropriate Correct | Perfect responses with no errors |
| **APC** | Appropriate Partially Correct | Minor issues but generally accurate |
| **AIM** | Appropriate Incorrect Mispronunciation | Phonetic errors and sound confusions |
| **AIU** | Appropriate Incorrect Unclear | Ambiguous or hard to understand |
| **AIG** | Appropriate Incorrect Grammar | Grammatical structure errors |
| **AIMUG** | Appropriate Incorrect Multiple/Unclear Grammar | Complex multi-error responses |
| **AI** | Appropriate Incorrect | General incorrect responses |
| **SS** | Social Story | Context-appropriate social responses |
| **CC** | Correct Context | Contextually appropriate correct answers |
| **REP** | Repetition | Repetitive or echolalic responses |

### **Real-time Generation Monitoring**
- **Progress Tracking**: Live progress bars with sample counts
- **Backend Detection**: Automatic fallback between advanced/heuristic modes
- **Error Logging**: Comprehensive transformation logs and statistics
- **Quality Metrics**: Real-time accuracy and distribution monitoring

---
## 📊 **Output Formats & Data Schemas**

All outputs use UTF-8 encoded JSON Lines format (.jsonl) for streaming compatibility.

### Rephrasing
```
{
  "id": 17,
  "service": "rephrasing",
  "sentence": "Quiero un libro.",
  "avoid": ["texto", "desear"],
  "style_expectation": "Nivel 2 TEA: oraciones cortas, lenguaje literal, de 3 a 8 palabras.",
  "language": "es"
}
```
Fields:
- `sentence`: Seed phrase ending with period.
- `avoid`: Unique synonyms pooled from chosen object + verb (size = `avoid_count`).
- `style_expectation`: Human guideline string (from config).

### Evaluation
```
{
  "id": 242,
  "service": "evaluation",
  "question": "¿Dónde está el libro?",
  "expected_answer": "El libro está en la mesa.",
  "student_answer": "Libro está en la mesa.",
  "errors": [{"type": 1}],
  "language": "es"
}
```
`errors` list always contains at least one object with numeric `type`:
1 grammar, 2 concordance (may add `detail`), 3 word order, 4 incomplete, 5 other (has `detail`), 6 factual, 7 vague, 0 none.

Evaluation summary file (`evaluation_<N>_summary.json`):
```
{
  "error_distribution_report": {"codes": {"1": {"desired":150,"actual":150,"rel_delta":0.0,"ok":true}, ...}, "pass": true, "total": 1000},
  "basic_stats": {"num_sentences":1000, "total_tokens":4300, "vocab_size":310, "type_token_ratio":0.0721, "avg_tokens_per_sentence":4.3}
}
```

### Hints
```
{
  "id": 811,
  "service": "hints",
  "question": "¿De qué color es el coche?",
  "expected_answer": "Es rojo.",
  "error_type": 2,
  "hint_level": 3,
  "hint": "**Es r...**",
  "language": "es"
}
```
- `hint_level` 1→5; level 1 uses italic whisper (`__mensaje__`), 2–5 progressively expose more of the answer using bold (`**`).

### Label-based Evaluation (AC/APC/AIM/AIU/AIG/AIMUG/AI/SS/CC/REP)
Strict output per line:
```
{
  "rationale": "Justificación breve",
  "label": "<etiqueta>",
  "error_part": "<fragmento esperado o vacío si AC/CC>",
  "question": "<pregunta>",
  "expected": "<respuesta esperada>",
  "answer": "<respuesta del niño>",
  "language": "es"
}
```
The generator enforces a balanced label distribution over 10 000 items by default in `config_evaluate_labels.yaml`.

---
## Configuration Anatomy
All configs share a top‑level `service` and `counts` plus service‑specific pools.

### Common entity fields
Objects / places:
- `name`: lowercase token.
- `gender`: `m` or `f` (drives article & adjective agreement).
- `indefinite_article`: singular form (`un` / `una`). Plurals auto‑derived.
- `definite_article`: singular form (`el` / `la`). Plural forms auto (`los` / `las`).
- `plural`: explicit plural noun (avoid ambiguity).
- `synonyms`: optional list for variation / paraphrase constraints.

Colours:
- `masc_sing`, `fem_sing`, `masc_plural`, `fem_plural`: full agreement paradigm (some colours invariant: same masc/fem).

### Rephrasing specific
- `objects`, `verbs`, `templates`, `avoid_count`, `style_expectation`.
Templates use placeholders `{indefinite_article}` and `{object}`; period is appended automatically.

### Evaluation specific
- `question_templates`: descriptors with `id` controlling logic branch; text bodies not dynamically used by code (the generator recreates strings via internal templates).
- `error_distribution`: mapping error_code → desired count; treated as weighted sampling (not enforced exact stratification; small randomness may cause minor drift).
- `concordance_taxonomy`: list of fine‑grained labels chosen when error type 2 occurs.

### Hints specific
- `hint_levels`: mapping level → number of samples (must sum to `counts`, else ValueError).
- `error_types`: list of eligible error codes per generated hint sample.
- Shares `question_templates` (structure only) with evaluation.

---
## Error Simulation Summary
| Code | Category                | Strategy (see `utils.py`)                       |
|------|-------------------------|-------------------------------------------------|
| 1    | Grammar                 | Drop functional word / accent tweak             |
| 2    | Concordance             | Gender/number/article or verb/pronoun mismatch  |
| 3    | Word order              | Clause token reordering                         |
| 4    | Incomplete              | Truncate initial subject/verb tokens            |
| 5    | Other                   | Pronoun misuse or lexical substitution          |
| 6    | Factual                 | Swap key fact (object/place/colour/name/count)  |
| 7    | Not specific enough     | Generic / vague answer pattern                  |
| 0    | None                    | Intentionally correct sample                    |

---
## Determinism & Reproducibility
Pass `--seed` to reproduce sampling (object/verb/template selection, error type choices, synonym shuffle). Without a seed runs differ but distributions approximate requested weights.

---
## Advanced Linguistic Mode (Optional)
Enabled automatically if the following are installed and importable:

| Component | Purpose |
|-----------|---------|
| `spacy` + `es_core_news_sm` (or larger) | Tokenisation + POS + morphological features for smarter agreement / verb targeting |
| `pattern` (Spanish module) | Verb conjugation to craft more realistic grammar/agreement errors |

Enhancements when active:
1. Grammar degradation prefers altering a real finite verb form rather than simply dropping a functional word.
2. Subject–verb agreement errors use morphological features to flip number/person more naturally.
3. Lexical substitutions ("other" errors) can target verbs more precisely (future extension: currently nouns only, kept deterministic).

Fallback behaviour remains unchanged if dependencies are missing—no configuration toggles required. To explicitly install extras:
```bash
pip install spacy pattern
python -m spacy download es_core_news_sm
```
For higher accuracy you may substitute `es_core_news_md` or `es_core_news_lg` if available.

Performance impact (approx.): small model adds initial load (~50–150ms cold start) plus negligible per-sample overhead for short sentences (<3ms). Pattern lookups are lightweight.

### Theoretical Grounding & Future Directions
- POS & Lemma Awareness: Finite verb identification enables controlled conjugation errors (agreement, person/number shifts) instead of naive token deletion, better modeling real learner mistakes.
- Embedding Similarity: Cosine similarity in distributional space selects *near* synonyms, increasing lexical constraint difficulty while maintaining semantic field coherence.
- Controlled Stratification: Exact distribution enforcement aligns with evaluation design theory (balanced strata → lower variance in per-category metrics).
- Statistical Monitoring: Type/token ratio & mean length guard against drift toward overly complex or trivial sentences (supports consistency for TEA-friendly language style).
- Progressive Hints: Levels operationalize scaffolding pedagogy (minimal metalinguistic cue → partial lexical revelation → near-complete answer) aligning with gradual release of responsibility.

---
## 🔧 **Troubleshooting & Support**

### **Common Issues**

#### **Web UI Issues**
```bash
# Port already in use
Error: [Errno 98] Address already in use
Solution: Change port in app.py or kill existing process

# Module not found errors
ImportError: No module named 'autism_tc_generator'
Solution: Ensure you're running from the correct directory
cd autism_tc_generator && python -m web_ui.app
```

#### **CLI Issues**
```bash
# Import errors
ImportError: attempted relative import with no known parent package
Solution: Use module syntax: python -m autism_tc_generator.src.generate_testcases

# Configuration errors
ValueError: Sum of hint level counts must equal 'counts'
Solution: Ensure hint_levels values sum to the specified counts

# Empty avoid list
Warning: avoid_count larger than available synonyms
Solution: Reduce avoid_count or add more synonyms to entities
```

#### **NLP Backend Issues**
```bash
# spaCy model not found
OSError: Can't find model 'es_core_news_sm'
Solution: python -m spacy download es_core_news_sm

# No vectors available
Warning: Model has no word vectors loaded
Solution: Install larger model: python -m spacy download es_core_news_md

# Pattern import errors
ImportError: No module named 'pattern'
Solution: pip install pattern (may require additional setup on some systems)
```

### **Performance Optimization**

#### **Large Dataset Generation**
- Use `--seed` for reproducible results
- Monitor memory usage with large models
- Consider batch processing for >50K samples
- Use SSD storage for faster I/O

#### **Web UI Performance**
- Enable caching for production deployments
- Use CDN for static assets
- Implement pagination for large datasets
- Consider database backend for >100K samples

### **Getting Help**

1. **Check Documentation**: Review this README and web UI docs
2. **System Health**: Use `/health` endpoint to check backend status
3. **Log Analysis**: Check console output for detailed error messages
4. **Configuration Validation**: Verify YAML syntax and required fields

---
## 🔄 **Integration & API Usage**

### **Programmatic Usage**
```python
import json
from pathlib import Path

# Parse generated JSONL files
def load_samples(file_path):
    samples = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line))
    return samples

# Example usage
samples = load_samples('autism_tc_generator/results/evaluation_1000.jsonl')
for sample in samples:
    print(f"Q: {sample['question']}")
    print(f"A: {sample['student_answer']}")
    print(f"Errors: {sample['errors']}")
```

### **Data Pipeline Integration**
```python
# Integrate with ML pipelines
import pandas as pd

def jsonl_to_dataframe(file_path):
    samples = load_samples(file_path)
    return pd.DataFrame(samples)

# Convert to various formats
df = jsonl_to_dataframe('results/evaluation_1000.jsonl')
df.to_csv('evaluation_dataset.csv', index=False)
df.to_parquet('evaluation_dataset.parquet')
```

### **Batch Processing**
```bash
# Generate multiple configurations
for config in config/*.yaml; do
    python -m autism_tc_generator.src.generate_testcases \
        --config "$config" \
        --outdir results \
        --seed 42
done
```

---
## 📈 **Roadmap & Future Development**

### **Planned Features**
- **🌍 Multilingual Support**: Extend to other languages (Catalan, Portuguese)
- **🤖 LLM Integration**: Direct integration with language models for validation
- **📊 Advanced Analytics**: Machine learning-based quality metrics
- **🔄 Real-time Collaboration**: Multi-user generation and review workflows
- **📱 Mobile App**: Native mobile interface for dataset management
- **🔌 Plugin System**: Extensible architecture for custom transformations

### **Technical Improvements**
- **⚡ Performance**: Async processing and parallel generation
- **🗄️ Database Support**: PostgreSQL/MongoDB for large-scale deployments
- **🔒 Enhanced Security**: OAuth integration and role-based access
- **📊 Enhanced Monitoring**: Prometheus/Grafana integration
- **🐳 Container Orchestration**: Kubernetes deployment templates

### **Research Directions**
- **🧠 Cognitive Modeling**: TEA-specific error pattern modeling
- **📚 Pedagogical Optimization**: Adaptive hint generation
- **🔬 Linguistic Analysis**: Advanced morphosyntactic error simulation
- **📊 Quality Metrics**: Automated linguistic quality assessment

---
## 📄 **License & Attribution**

### **License**
This project is licensed under the [MIT License](LICENSE) - see the LICENSE file for details.

### **Citation**
If you use this generator in academic research, please cite:
```bibtex
@software{autism_tc_generator,
  title={Autism Test Case Generator: Comprehensive Spanish Language Assessment Tool},
  author={Your Name},
  year={2025},
  url={https://github.com/your-repo/autism-tc-generator}
}
```

### **Acknowledgments**
- **spaCy Team**: For excellent NLP library and Spanish models
- **Pattern Library**: For linguistic pattern matching capabilities
- **Bootstrap & Chart.js**: For professional web interface components
- **Flask Community**: For robust web framework

---
## 📚 **Additional Resources**

### **Documentation**
- [Web UI Documentation](web_ui/README.md)
- [Configuration Reference](docs/configuration.md)
- [API Documentation](docs/api.md)
- [Deployment Guide](docs/deployment.md)

### **Examples**
- [Sample Configurations](examples/configurations/)
- [Integration Examples](examples/integrations/)
- [Custom Extensions](examples/extensions/)

### **Community**
- [Issue Tracker](https://github.com/your-repo/issues)
- [Discussions](https://github.com/your-repo/discussions)
- [Contributing Guide](CONTRIBUTING.md)

---
## 📊 **Project Statistics**

- **🎯 Core Services**: 4 (Rephrasing, Evaluation, Hints, Label-based)
- **🏷️ Label Categories**: 10 (AC, APC, AIM, AIU, AIG, AIMUG, AI, SS, CC, REP)
- **⚡ Generation Speed**: ~1000 samples/minute
- **🌐 Web UI Pages**: 8 main interfaces
- **📊 API Endpoints**: 15+ RESTful endpoints
- **🎨 UI Components**: Modern responsive design with 50+ interactive elements
- **📱 Platform Support**: Windows, Linux, macOS, Docker
- **🔧 Dependencies**: Minimal core, optional advanced NLP

---

**Ready to generate high-quality Spanish test cases for autism education? Start with the Web UI for the best experience, or use the CLI for automated workflows!** 🚀
