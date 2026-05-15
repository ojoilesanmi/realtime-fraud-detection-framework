#!/usr/bin/env python3
"""Generate syntax-highlighted code screenshots for thesis appendix.

Uses Pygments for syntax highlighting and Pillow for image rendering.
Output: PNG images suitable for thesis appendix figures.
"""

import os
from pathlib import Path
from pygments import highlight
from pygments.lexers import PythonLexer, YamlLexer, get_lexer_by_name
from pygments.formatters import ImageFormatter
from pygments.styles import get_style_by_name

# Configuration
OUTPUT_DIR = Path(__file__).parent.parent / "thesis" / "appendix_figures"
SRC_DIR = Path(__file__).parent.parent / "src"
ROOT_DIR = Path(__file__).parent.parent

# Code sections to capture
CODE_SECTIONS = [
    {
        "name": "appendix_a1_fastapi_main",
        "title": "FastAPI Application Entry Point",
        "file": "src/api/main.py",
        "lines": (1, 54),
    },
    {
        "name": "appendix_a2_predict_endpoint",
        "title": "Fraud Prediction API Endpoint",
        "file": "src/api/routes/predictions.py",
        "lines": (131, 196),
    },
    {
        "name": "appendix_a3_transaction_schema",
        "title": "PaySim Transaction Input Schema",
        "file": "src/api/routes/predictions.py",
        "lines": (22, 60),
    },
    {
        "name": "appendix_a4_xgboost_model",
        "title": "XGBoost Fraud Detection Model",
        "file": "src/models/batch/xgboost_model.py",
        "lines": (1, 92),
    },
    {
        "name": "appendix_a5_lightgbm_model",
        "title": "LightGBM Model (Deployed)",
        "file": "src/models/batch/lightgbm_model.py",
        "lines": (1, 104),
    },
    {
        "name": "appendix_a6_paysim_loader",
        "title": "PaySim Dataset Loader",
        "file": "src/data/paysim_loader.py",
        "lines": (30, 99),
    },
    {
        "name": "appendix_a7_paysim_features",
        "title": "PaySim Feature Engineering",
        "file": "src/data/paysim_loader.py",
        "lines": (129, 178),
    },
    {
        "name": "appendix_a8_shap_explainer",
        "title": "SHAP Explainability Module",
        "file": "src/explainability/shap_explainer.py",
        "lines": (1, 124),
    },
    {
        "name": "appendix_a9_flink_client",
        "title": "Apache Flink REST Client",
        "file": "src/flink/client.py",
        "lines": (69, 143),
    },
    {
        "name": "appendix_a10_flink_velocity_sql",
        "title": "Flink Velocity Detection Job",
        "file": "src/flink/client.py",
        "lines": (277, 360),
    },
    {
        "name": "appendix_a11_kafka_consumer",
        "title": "Kafka Fraud Scoring Consumer",
        "file": "src/streaming/consumer.py",
        "lines": (1, 100),
    },
    {
        "name": "appendix_a12_kafka_producer",
        "title": "Kafka Transaction Producer",
        "file": "src/streaming/producer.py",
        "lines": (1, 100),
    },
    {
        "name": "appendix_a13_docker_services",
        "title": "Docker Compose Services",
        "file": "docker-compose.yml",
        "lines": (1, 76),
    },
]


def extract_lines(filepath: Path, start: int, end: int) -> str:
    """Extract specific lines from a file."""
    with open(filepath, "r") as f:
        lines = f.readlines()
    return "".join(lines[start - 1 : end])


def get_lexer(filename: str):
    """Get appropriate lexer based on file extension."""
    if filename.endswith(".py"):
        return PythonLexer()
    elif filename.endswith((".yml", ".yaml")):
        return YamlLexer()
    return PythonLexer()


def generate_code_image(code: str, output_path: Path, lexer, title: str = ""):
    """Generate syntax-highlighted code image."""
    formatter = ImageFormatter(
        style=get_style_by_name("monokai"),
        font_name="Menlo",
        font_size=11,
        line_numbers=True,
        line_number_bg="#272822",
        line_number_fg="#8f908a",
        image_pad=20,
    )
    
    result = highlight(code, lexer, formatter)
    
    with open(output_path, "wb") as f:
        f.write(result)
    
    return output_path


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Generating code screenshots to: {OUTPUT_DIR}")
    
    generated = []
    for section in CODE_SECTIONS:
        filepath = ROOT_DIR / section["file"]
        if not filepath.exists():
            print(f"  ⚠ Skipping {section['name']}: file not found")
            continue
        
        start, end = section["lines"]
        code = extract_lines(filepath, start, end)
        lexer = get_lexer(section["file"])
        
        output_path = OUTPUT_DIR / f"{section['name']}.png"
        generate_code_image(code, output_path, lexer, section["title"])
        
        print(f"  ✓ {section['name']}.png ({end - start + 1} lines)")
        generated.append(output_path)
    
    print(f"\nGenerated {len(generated)} code screenshots")
    return generated


if __name__ == "__main__":
    main()
