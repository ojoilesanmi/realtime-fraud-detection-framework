"""Report generation for model evaluation and thesis."""

from dataclasses import dataclass
from typing import Dict, Any, List, Optional
from datetime import datetime
from pathlib import Path
import json

import numpy as np

from src.evaluation.metrics import ClassificationMetrics, FraudMetricsCalculator
from src.evaluation.latency import LatencyStats
from src.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ModelComparisonEntry:
    """Entry for model comparison table."""
    model_name: str
    model_type: str
    metrics: ClassificationMetrics
    latency: Optional[LatencyStats] = None
    hyperparameters: Dict[str, Any] = None


class EvaluationReportGenerator:
    """Generate comprehensive evaluation reports for thesis."""
    
    def __init__(self, output_dir: str = "./reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_model_comparison_report(
        self,
        entries: List[ModelComparisonEntry],
        dataset_name: str = "creditcard",
    ) -> Dict[str, Any]:
        """Generate model comparison report."""
        report = {
            "title": "Model Comparison Report",
            "dataset": dataset_name,
            "generated_at": datetime.utcnow().isoformat(),
            "n_models": len(entries),
            "models": [],
            "summary": {},
        }
        
        # Process each model
        for entry in entries:
            model_data = {
                "name": entry.model_name,
                "type": entry.model_type,
                "metrics": entry.metrics.to_dict(),
            }
            if entry.latency:
                model_data["latency"] = entry.latency.to_dict()
            if entry.hyperparameters:
                model_data["hyperparameters"] = entry.hyperparameters
            report["models"].append(model_data)
        
        # Generate summary statistics
        if entries:
            report["summary"] = {
                "best_roc_auc": max(e.metrics.roc_auc for e in entries),
                "best_pr_auc": max(e.metrics.pr_auc for e in entries),
                "best_f1": max(e.metrics.f1 for e in entries),
                "best_model_roc_auc": max(entries, key=lambda e: e.metrics.roc_auc).model_name,
                "best_model_f1": max(entries, key=lambda e: e.metrics.f1).model_name,
            }
            
            if any(e.latency for e in entries):
                latency_entries = [e for e in entries if e.latency]
                report["summary"]["fastest_model"] = min(
                    latency_entries, key=lambda e: e.latency.mean_ms
                ).model_name
        
        # Save report
        report_path = self.output_dir / f"model_comparison_{dataset_name}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        
        logger.info("Model comparison report generated", path=str(report_path))
        return report
    
    def generate_latex_table(
        self,
        entries: List[ModelComparisonEntry],
        metrics: List[str] = None,
    ) -> str:
        """Generate LaTeX table for thesis."""
        if metrics is None:
            metrics = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
        
        # Table header
        header = "\\begin{table}[htbp]\n\\centering\n\\caption{Model Comparison Results}\n"
        header += "\\begin{tabular}{l" + "r" * len(metrics) + "}\n\\toprule\n"
        header += "Model & " + " & ".join([m.replace("_", " ").title() for m in metrics]) + " \\\\\n"
        header += "\\midrule\n"
        
        # Table rows
        rows = []
        for entry in entries:
            row_values = [entry.model_name]
            for metric in metrics:
                value = getattr(entry.metrics, metric, 0)
                row_values.append(f"{value:.4f}")
            rows.append(" & ".join(row_values) + " \\\\")
        
        # Table footer
        footer = "\\bottomrule\n\\end{tabular}\n\\label{tab:model_comparison}\n\\end{table}"
        
        latex_table = header + "\n".join(rows) + "\n" + footer
        
        # Save to file
        table_path = self.output_dir / "model_comparison_table.tex"
        with open(table_path, "w") as f:
            f.write(latex_table)
        
        logger.info("LaTeX table generated", path=str(table_path))
        return latex_table
    
    def generate_summary_statistics(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        model_name: str,
    ) -> Dict[str, Any]:
        """Generate detailed summary statistics for a single model."""
        calculator = FraudMetricsCalculator()
        
        # Calculate metrics at different thresholds
        thresholds = [0.3, 0.5, 0.7]
        threshold_results = {}
        
        for thresh in thresholds:
            metrics = calculator.calculate_all(y_true, y_pred_proba, threshold=thresh)
            threshold_results[str(thresh)] = metrics.to_dict()
        
        # Find optimal threshold
        optimal_thresh, optimal_f1 = calculator.find_optimal_threshold(
            y_true, y_pred_proba, metric="f1"
        )
        
        # Get curve data
        curve_data = calculator.get_curve_data(y_true, y_pred_proba)
        
        summary = {
            "model_name": model_name,
            "generated_at": datetime.utcnow().isoformat(),
            "dataset_stats": {
                "n_samples": len(y_true),
                "n_fraud": int(np.sum(y_true)),
                "fraud_rate": float(np.mean(y_true)),
            },
            "metrics_by_threshold": threshold_results,
            "optimal_threshold": {
                "threshold": optimal_thresh,
                "f1_score": optimal_f1,
            },
            "curve_data": curve_data,
        }
        
        # Save summary
        summary_path = self.output_dir / f"summary_{model_name}.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        
        return summary
