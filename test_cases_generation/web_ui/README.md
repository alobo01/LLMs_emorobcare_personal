# Autism Test Case Generator - Web UI

Professional web interface for managing and analyzing generated autism test cases.

## Features

- **Dashboard**: Overview of datasets with interactive charts and statistics
- **Sample Browser**: Search, filter, and paginate through test cases
- **Detailed Views**: In-depth analysis of individual samples with transformation breakdowns
- **Health Monitoring**: Backend status checks and performance metrics
- **Test Case Generation**: Real-time generation with progress tracking
- **Responsive Design**: Modern Bootstrap 5 interface optimized for desktop and mobile

## Quick Start

### Prerequisites

1. Python 3.8+ with the main autism test case generator installed
2. Optional: spaCy with Spanish model for advanced transformations

### Installation

1. Install Flask dependencies:
```bash
cd web_ui
pip install -r requirements.txt
```

2. Ensure the main generator is working:
```bash
cd ..
python -m autism_tc_generator.src.generate_testcases config/config_evaluation.yaml
```

### Running the Web UI

1. Start the Flask development server:
```bash
cd web_ui
python app.py
```

2. Open your browser to: `http://localhost:5000`

3. Use the interface to:
   - View existing datasets on the Dashboard
   - Browse samples with filtering and search
   - Monitor system health and backends
   - Generate new test case datasets

## Configuration

The web UI automatically discovers available configuration files from the `../config/` directory. Supported configurations:

- `config_evaluation.yaml` - Evaluation labels (10k balanced samples)
- `config_hints.yaml` - Hint generation
- `config_rephrasing.yaml` - Text rephrasing

## API Endpoints

- `GET /` - Dashboard with dataset overview
- `GET /samples/<dataset>` - Browse samples from specific dataset
- `GET /sample/<dataset>/<int:index>` - Detailed view of individual sample
- `GET /health` - System health monitoring
- `GET /generate` - Test case generation interface
- `POST /api/generate` - Start background generation
- `GET /api/generation-status` - Check generation progress
- `GET /download/<filename>` - Download generated files

## Technical Details

### Architecture
- **Frontend**: Bootstrap 5, Chart.js, vanilla JavaScript
- **Backend**: Flask with Jinja2 templating
- **Data**: JSON Lines format for datasets
- **NLP**: Integration with spaCy for advanced transformations

### Performance
- Pagination for large datasets (50 samples per page)
- Async generation with progress tracking
- Client-side filtering and search
- Optimized JSON parsing and caching

### Browser Support
- Chrome/Edge 90+
- Firefox 88+
- Safari 14+
- Mobile browsers with responsive design

## Development

### File Structure
```
web_ui/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── templates/            # Jinja2 templates
│   ├── base.html         # Base layout with Bootstrap/Chart.js
│   ├── dashboard.html    # Dataset overview and charts
│   ├── samples.html      # Sample browser with filtering
│   ├── sample_detail.html # Individual sample analysis
│   ├── health.html       # System health monitoring
│   └── generate.html     # Test case generation interface
└── README.md            # This file
```

### Adding New Features

1. **New Visualizations**: Add Chart.js components to `dashboard.html`
2. **Additional Filters**: Extend the filtering logic in `samples.html`
3. **New Backends**: Add health checks in the `/health` route
4. **Custom Transformations**: Integrate with the main generator utilities

### Security Notes

- This is a development server - use a production WSGI server for deployment
- File access is restricted to the generator's output directory
- Input validation is performed on all API endpoints
- CSRF protection should be added for production use

## Troubleshooting

### Common Issues

1. **"Module not found" errors**: Ensure the main generator package is in your Python path
2. **Empty datasets**: Check that result files exist in the `../results/` directory
3. **Generation fails**: Verify configuration files are valid YAML
4. **Charts not loading**: Check browser console for JavaScript errors

### Debug Mode

Enable Flask debug mode for detailed error messages:
```bash
export FLASK_DEBUG=1  # Linux/Mac
$env:FLASK_DEBUG=1    # Windows PowerShell
python app.py
```

### Logs

Generation logs are displayed in real-time during test case creation. Check the console output for detailed transformation information when advanced backends are enabled.

## License

This web interface is part of the Autism Test Case Generator project and follows the same licensing terms.
