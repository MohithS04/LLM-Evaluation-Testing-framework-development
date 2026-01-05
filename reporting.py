"""
Evaluation reporting and visualization module.

Generates reports, visualizations, and exports evaluation results.
"""
import json
import csv
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
import logging

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    logging.warning("matplotlib/seaborn not available. Visualization features will be disabled.")

logger = logging.getLogger(__name__)


class EvaluationReporter:
    """Generates reports and visualizations from evaluation results."""
    
    def __init__(self, output_dir: Optional[Path] = None):
        """
        Initialize reporter.
        
        Args:
            output_dir: Directory for saving reports
        """
        self.output_dir = output_dir or Path("evaluation_reports")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        if MATPLOTLIB_AVAILABLE:
            sns.set_style("whitegrid")
            plt.rcParams['figure.figsize'] = (12, 6)
    
    def generate_text_report(
        self,
        evaluation_results: Dict[str, Any],
        output_path: Optional[Path] = None
    ) -> str:
        """
        Generate a text-based evaluation report.
        
        Args:
            evaluation_results: Evaluation results dictionary
            output_path: Optional path to save report
            
        Returns:
            Report text
        """
        suite_name = evaluation_results.get("suite_name", "Unknown")
        timestamp = evaluation_results.get("timestamp", "")
        num_cases = evaluation_results.get("num_test_cases", 0)
        metrics = evaluation_results.get("aggregate_metrics", {})
        results = evaluation_results.get("results", [])
        
        report_lines = [
            "=" * 80,
            f"EVALUATION REPORT: {suite_name}",
            "=" * 80,
            f"Timestamp: {timestamp}",
            f"Test Cases: {num_cases}",
            "",
            "AGGREGATE METRICS",
            "-" * 80
        ]
        
        # Add metrics
        for metric_name, value in sorted(metrics.items()):
            if isinstance(value, float):
                report_lines.append(f"  {metric_name}: {value:.4f}")
            else:
                report_lines.append(f"  {metric_name}: {value}")
        
        report_lines.extend([
            "",
            "PER-CASE RESULTS",
            "-" * 80
        ])
        
        # Add per-case results
        for i, result in enumerate(results, 1):
            report_lines.extend([
                f"\nTest Case {i}: {result.get('test_case_id', 'N/A')}",
                f"  Question: {result.get('question', 'N/A')[:100]}...",
                f"  Execution Time: {result.get('execution_time', 0):.3f}s",
            ])
            
            case_metrics = result.get("metrics", {})
            if case_metrics:
                report_lines.append("  Metrics:")
                for metric_name, value in sorted(case_metrics.items()):
                    if isinstance(value, float):
                        report_lines.append(f"    {metric_name}: {value:.4f}")
                    else:
                        report_lines.append(f"    {metric_name}: {value}")
        
        report_text = "\n".join(report_lines)
        
        # Save to file
        if output_path is None:
            output_path = self.output_dir / f"report_{suite_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        with open(output_path, 'w') as f:
            f.write(report_text)
        
        logger.info(f"Text report saved to {output_path}")
        return report_text
    
    def generate_html_report(
        self,
        evaluation_results: Dict[str, Any],
        output_path: Optional[Path] = None
    ) -> str:
        """
        Generate an HTML evaluation report.
        
        Args:
            evaluation_results: Evaluation results dictionary
            output_path: Optional path to save report
            
        Returns:
            HTML report string
        """
        suite_name = evaluation_results.get("suite_name", "Unknown")
        timestamp = evaluation_results.get("timestamp", "")
        num_cases = evaluation_results.get("num_test_cases", 0)
        metrics = evaluation_results.get("aggregate_metrics", {})
        results = evaluation_results.get("results", [])
        
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Evaluation Report: {suite_name}</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #555;
            margin-top: 30px;
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin: 20px 0;
        }}
        .metric-card {{
            background-color: #f9f9f9;
            padding: 15px;
            border-radius: 5px;
            border-left: 4px solid #4CAF50;
        }}
        .metric-name {{
            font-weight: bold;
            color: #666;
            font-size: 0.9em;
        }}
        .metric-value {{
            font-size: 1.5em;
            color: #333;
            margin-top: 5px;
        }}
        .test-case {{
            margin: 20px 0;
            padding: 15px;
            background-color: #f9f9f9;
            border-radius: 5px;
            border-left: 4px solid #2196F3;
        }}
        .question {{
            font-weight: bold;
            color: #333;
            margin-bottom: 10px;
        }}
        .answer {{
            color: #666;
            margin: 10px 0;
            padding: 10px;
            background-color: white;
            border-radius: 3px;
        }}
        .metrics {{
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 10px;
        }}
        .metric-badge {{
            background-color: #e3f2fd;
            padding: 5px 10px;
            border-radius: 3px;
            font-size: 0.9em;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #4CAF50;
            color: white;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Evaluation Report: {suite_name}</h1>
        <p><strong>Timestamp:</strong> {timestamp}</p>
        <p><strong>Test Cases:</strong> {num_cases}</p>
        
        <h2>Aggregate Metrics</h2>
        <div class="metrics-grid">
"""
        
        # Add metric cards
        for metric_name, value in sorted(metrics.items()):
            if isinstance(value, float):
                value_str = f"{value:.4f}"
            else:
                value_str = str(value)
            
            html += f"""
            <div class="metric-card">
                <div class="metric-name">{metric_name}</div>
                <div class="metric-value">{value_str}</div>
            </div>
"""
        
        html += """
        </div>
        
        <h2>Detailed Results</h2>
"""
        
        # Add per-case results
        for i, result in enumerate(results, 1):
            question = result.get("question", "N/A")
            predicted = result.get("predicted_answer", "N/A")
            expected = result.get("expected_answer", "")
            case_metrics = result.get("metrics", {})
            
            html += f"""
        <div class="test-case">
            <div class="question">Test Case {i}: {question[:200]}{'...' if len(question) > 200 else ''}</div>
            <div class="answer">
                <strong>Predicted:</strong> {predicted[:500]}{'...' if len(predicted) > 500 else ''}
            </div>
"""
            
            if expected:
                html += f"""
            <div class="answer">
                <strong>Expected:</strong> {expected[:500]}{'...' if len(expected) > 500 else ''}
            </div>
"""
            
            if case_metrics:
                html += """
            <div class="metrics">
"""
                for metric_name, value in sorted(case_metrics.items()):
                    if isinstance(value, float):
                        value_str = f"{value:.4f}"
                    else:
                        value_str = str(value)
                    html += f'                <span class="metric-badge">{metric_name}: {value_str}</span>\n'
                
                html += """
            </div>
"""
            
            html += """
        </div>
"""
        
        html += """
    </div>
</body>
</html>
"""
        
        # Save to file
        if output_path is None:
            output_path = self.output_dir / f"report_{suite_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        
        with open(output_path, 'w') as f:
            f.write(html)
        
        logger.info(f"HTML report saved to {output_path}")
        return html
    
    def generate_csv_report(
        self,
        evaluation_results: Dict[str, Any],
        output_path: Optional[Path] = None
    ) -> Path:
        """
        Generate a CSV report.
        
        Args:
            evaluation_results: Evaluation results dictionary
            output_path: Optional path to save report
            
        Returns:
            Path to saved CSV file
        """
        suite_name = evaluation_results.get("suite_name", "Unknown")
        results = evaluation_results.get("results", [])
        
        if output_path is None:
            output_path = self.output_dir / f"report_{suite_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        # Get all metric keys
        all_metric_keys = set()
        for result in results:
            all_metric_keys.update(result.get("metrics", {}).keys())
        
        # Write CSV
        with open(output_path, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            header = ["test_case_id", "question", "predicted_answer", "expected_answer", "execution_time"]
            header.extend(sorted(all_metric_keys))
            writer.writerow(header)
            
            # Rows
            for result in results:
                row = [
                    result.get("test_case_id", ""),
                    result.get("question", ""),
                    result.get("predicted_answer", ""),
                    result.get("expected_answer", ""),
                    result.get("execution_time", 0.0)
                ]
                
                metrics = result.get("metrics", {})
                for metric_key in sorted(all_metric_keys):
                    row.append(metrics.get(metric_key, ""))
                
                writer.writerow(row)
        
        logger.info(f"CSV report saved to {output_path}")
        return output_path
    
    def generate_comparison_report(
        self,
        comparison_results: Dict[str, Any],
        output_path: Optional[Path] = None
    ) -> str:
        """
        Generate a comparison report for A/B testing.
        
        Args:
            comparison_results: Comparison results dictionary
            output_path: Optional path to save report
            
        Returns:
            Report text
        """
        eval1_name = comparison_results.get("evaluation1", "Model 1")
        eval2_name = comparison_results.get("evaluation2", "Model 2")
        comparisons = comparison_results.get("metric_comparisons", {})
        
        report_lines = [
            "=" * 80,
            f"A/B TEST COMPARISON REPORT",
            "=" * 80,
            f"Model 1: {eval1_name}",
            f"Model 2: {eval2_name}",
            f"Timestamp: {comparison_results.get('timestamp', '')}",
            "",
            "METRIC COMPARISONS",
            "-" * 80
        ]
        
        for metric_name, comp in sorted(comparisons.items()):
            val1 = comp.get("value1", 0.0)
            val2 = comp.get("value2", 0.0)
            diff = comp.get("difference", 0.0)
            pct_change = comp.get("percent_change", 0.0)
            winner = comp.get("winner", "tie")
            
            report_lines.extend([
                f"\n{metric_name}:",
                f"  Model 1: {val1:.4f}",
                f"  Model 2: {val2:.4f}",
                f"  Difference: {diff:+.4f} ({pct_change:+.2f}%)",
                f"  Winner: {winner}"
            ])
        
        report_text = "\n".join(report_lines)
        
        if output_path is None:
            output_path = self.output_dir / f"comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        with open(output_path, 'w') as f:
            f.write(report_text)
        
        logger.info(f"Comparison report saved to {output_path}")
        return report_text
    
    def generate_visualizations(
        self,
        evaluation_results: Dict[str, Any],
        output_dir: Optional[Path] = None
    ) -> List[Path]:
        """
        Generate visualization plots.
        
        Args:
            evaluation_results: Evaluation results dictionary
            output_dir: Optional directory for saving plots
            
        Returns:
            List of paths to saved plot files
        """
        if not MATPLOTLIB_AVAILABLE:
            logger.warning("Matplotlib not available. Skipping visualizations.")
            return []
        
        if output_dir is None:
            output_dir = self.output_dir / "plots"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        suite_name = evaluation_results.get("suite_name", "Unknown")
        results = evaluation_results.get("results", [])
        metrics = evaluation_results.get("aggregate_metrics", {})
        
        saved_plots = []
        
        # Get all metric keys
        all_metric_keys = set()
        for result in results:
            all_metric_keys.update(result.get("metrics", {}).keys())
        
        # Plot 1: Metric distribution
        if all_metric_keys:
            fig, axes = plt.subplots(1, min(3, len(all_metric_keys)), figsize=(15, 5))
            if len(all_metric_keys) == 1:
                axes = [axes]
            
            for idx, metric_key in enumerate(list(all_metric_keys)[:3]):
                values = [r.get("metrics", {}).get(metric_key, 0.0) for r in results]
                axes[idx].hist(values, bins=20, edgecolor='black', alpha=0.7)
                axes[idx].set_title(f"Distribution: {metric_key}")
                axes[idx].set_xlabel("Score")
                axes[idx].set_ylabel("Frequency")
            
            plt.tight_layout()
            plot_path = output_dir / f"{suite_name}_metric_distribution.png"
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            saved_plots.append(plot_path)
        
        # Plot 2: Execution time
        execution_times = [r.get("execution_time", 0.0) for r in results]
        if execution_times:
            plt.figure(figsize=(10, 6))
            plt.plot(range(len(execution_times)), execution_times, marker='o')
            plt.title("Execution Time per Test Case")
            plt.xlabel("Test Case Index")
            plt.ylabel("Execution Time (seconds)")
            plt.grid(True, alpha=0.3)
            plot_path = output_dir / f"{suite_name}_execution_time.png"
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            saved_plots.append(plot_path)
        
        logger.info(f"Generated {len(saved_plots)} visualization plots")
        return saved_plots

