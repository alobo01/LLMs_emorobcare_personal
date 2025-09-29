#!/usr/bin/env python3
"""
Demo script for the Enhanced LLM Benchmark Dashboard
Shows key features and API endpoints
"""

import requests
import json
import time
from datetime import datetime

def test_api_endpoints():
    """Test all API endpoints to ensure they're working"""
    base_url = "http://localhost:5000/api"
    
    endpoints = [
        "/health",
        "/engine", 
        "/status",
        "/progress",
        "/stats",
        "/runs",
        "/errors",
        "/debug/schema",
        "/debug/sample",
        "/debug/dbpath"
    ]
    
    print("🚀 Testing Enhanced LLM Benchmark Dashboard API")
    print("=" * 50)
    
    for endpoint in endpoints:
        try:
            response = requests.get(f"{base_url}{endpoint}", timeout=5)
            if response.status_code == 200:
                print(f"✅ {endpoint} - OK")
            else:
                print(f"❌ {endpoint} - Status: {response.status_code}")
        except Exception as e:
            print(f"🔴 {endpoint} - Error: {str(e)}")
    
    print("\n🎯 Key Features Available:")
    print("- Professional dark theme with glassmorphism effects")
    print("- Real-time progress monitoring with auto-refresh")
    print("- Advanced filtering and search capabilities")
    print("- Export functionality (CSV, JSON)")
    print("- Interactive service panels for testing")
    print("- Toast notifications and loading animations")
    print("- Responsive design for all devices")
    print("- Health checks and system monitoring")

def demo_interactive_services():
    """Demonstrate the interactive service testing capabilities"""
    print("\n🛠 Interactive Services Demo")
    print("=" * 30)
    
    services = {
        "Rephrasing": {
            "description": "Generate alternative sentences avoiding banned words",
            "example": "Original: 'The cat sat on the mat' → Alternatives with variations"
        },
        "Evaluation": {
            "description": "Analyze text quality and detect grammatical errors",
            "example": "Check grammar, concordance, word order, completeness"
        },
        "Hints": {
            "description": "Provide contextual hints at different difficulty levels",
            "example": "From subtle suggestions to nearly complete answers"
        }
    }
    
    for service, info in services.items():
        print(f"\n🔧 {service} Service:")
        print(f"   📝 {info['description']}")
        print(f"   💡 {info['example']}")

def show_ui_features():
    """Showcase the professional UI features"""
    print("\n🎨 Professional UI Features")
    print("=" * 30)
    
    features = [
        "🌙 Dark theme with gradient backgrounds",
        "✨ Glassmorphism effects and animations",
        "📊 Real-time dashboard with metrics",
        "🔍 Advanced search and filtering",
        "📤 Export capabilities (CSV, JSON, PDF)",
        "🎯 Interactive service testing panels",
        "📱 Responsive design for all devices",
        "🔔 Toast notifications system",
        "⌨️ Keyboard shortcuts support",
        "💾 Auto-save functionality",
        "📈 Performance analytics",
        "🛡️ Error handling and validation"
    ]
    
    for feature in features:
        print(f"   {feature}")

if __name__ == "__main__":
    print("🎉 Enhanced LLM Benchmark Dashboard")
    print("Professional Analytics Platform")
    print(f"Demo executed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Test API endpoints
    test_api_endpoints()
    
    # Demo interactive services
    demo_interactive_services()
    
    # Show UI features
    show_ui_features()
    
    print("\n🚀 Access the dashboard at: http://localhost:5000")
    print("💡 Try the interactive features and professional interface!")
