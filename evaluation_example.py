#!/usr/bin/env python3
"""
Example script demonstrating how to use the LLM Evaluation & Testing Framework.

This script shows:
1. Creating a test suite
2. Running an evaluation
3. Generating reports
4. Using advanced metrics
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.evaluation import (
    LLMEvaluator,
    TestSuite,
    TestCase,
    EvaluationReporter,
    BenchmarkManager,
    AdvancedMetrics
)
from app.retrieval.vector_store import get_vector_store
from app.llm.qa_chain import QAChain
from app.ingestion.load_portfolios import PortfolioLoader


def example_create_test_suite():
    """Example: Create a test suite programmatically."""
    print("=" * 60)
    print("Example 1: Creating a Test Suite")
    print("=" * 60)
    
    # Create a new test suite
    suite = TestSuite(
        name="example_benchmark",
        description="Example benchmark for demonstration"
    )
    
    # Add test cases
    test_cases = [
        TestCase(
            id="example_1",
            question="What are the main risk factors?",
            expected_answer="The main risk factors include market volatility and liquidity risk.",
            expected_keywords=["risk", "volatility", "liquidity"],
            category="risk_analysis",
            difficulty="medium"
        ),
        TestCase(
            id="example_2",
            question="What is the investment strategy?",
            expected_answer="The strategy focuses on long-term growth.",
            expected_keywords=["strategy", "growth"],
            category="strategy",
            difficulty="easy"
        )
    ]
    
    for tc in test_cases:
        suite.add_test_case(tc)
    
    print(f"Created test suite '{suite.name}' with {len(suite.test_cases)} test cases")
    return suite


def example_run_evaluation(suite: TestSuite):
    """Example: Run evaluation on a test suite."""
    print("\n" + "=" * 60)
    print("Example 2: Running Evaluation")
    print("=" * 60)
    
    try:
        # Initialize components
        print("Initializing components...")
        vector_store = get_vector_store()
        portfolio_loader = PortfolioLoader()
        qa_chain = QAChain(vector_store=vector_store, portfolio_loader=portfolio_loader)
        
        # Create evaluator
        evaluator = LLMEvaluator(qa_chain=qa_chain, vector_store=vector_store)
        
        # Run evaluation
        print(f"Running evaluation on '{suite.name}'...")
        results = evaluator.evaluate_test_suite(suite, save_results=True)
        
        # Print summary
        print("\nEvaluation Summary:")
        print(f"  Test Cases: {results['num_test_cases']}")
        print(f"  Aggregate Metrics:")
        for metric, value in results['aggregate_metrics'].items():
            if isinstance(value, float):
                print(f"    {metric}: {value:.4f}")
            else:
                print(f"    {metric}: {value}")
        
        return results
    
    except Exception as e:
        print(f"Error running evaluation: {e}")
        print("Note: Make sure documents are ingested and vector store is initialized")
        return None


def example_generate_reports(results):
    """Example: Generate evaluation reports."""
    if results is None:
        return
    
    print("\n" + "=" * 60)
    print("Example 3: Generating Reports")
    print("=" * 60)
    
    reporter = EvaluationReporter()
    
    # Generate text report
    print("Generating text report...")
    reporter.generate_text_report(results)
    
    # Generate HTML report
    print("Generating HTML report...")
    reporter.generate_html_report(results)
    
    # Generate CSV report
    print("Generating CSV report...")
    reporter.generate_csv_report(results)
    
    # Generate visualizations
    print("Generating visualizations...")
    reporter.generate_visualizations(results)
    
    print("\nReports generated successfully!")


def example_advanced_metrics():
    """Example: Using advanced metrics."""
    print("\n" + "=" * 60)
    print("Example 4: Advanced Metrics")
    print("=" * 60)
    
    metrics = AdvancedMetrics()
    
    predicted = "The main risk factors include market volatility and liquidity risk."
    reference = "The main risk factors include market volatility, liquidity risk, and credit risk."
    
    # Calculate semantic similarity
    similarity = metrics.calculate_semantic_similarity(predicted, reference)
    print(f"Semantic Similarity: {similarity:.4f}")
    
    # Calculate BLEU score
    bleu = metrics.calculate_bleu_score(predicted, reference)
    print(f"BLEU Score: {bleu:.4f}")
    
    # Calculate ROUGE scores
    rouge_scores = metrics.calculate_rouge_scores(predicted, reference)
    print(f"ROUGE-1: {rouge_scores['rouge1']:.4f}")
    print(f"ROUGE-2: {rouge_scores['rouge2']:.4f}")
    print(f"ROUGE-L: {rouge_scores['rougeL']:.4f}")
    
    # Calculate all metrics
    all_metrics = metrics.calculate_all_metrics(predicted, reference)
    print("\nAll Metrics:")
    for metric_name, value in all_metrics.items():
        print(f"  {metric_name}: {value:.4f}")


def example_benchmark_management():
    """Example: Benchmark management."""
    print("\n" + "=" * 60)
    print("Example 5: Benchmark Management")
    print("=" * 60)
    
    manager = BenchmarkManager()
    
    # Create sample benchmark
    print("Creating sample benchmark...")
    suite = manager.create_sample_benchmark()
    
    # Export to JSON
    json_path = manager.export_to_json(suite)
    print(f"Exported to JSON: {json_path}")
    
    # Export to CSV
    csv_path = manager.export_to_csv(suite)
    print(f"Exported to CSV: {csv_path}")
    
    # List benchmarks
    benchmarks = manager.list_benchmarks()
    print(f"\nAvailable benchmarks: {benchmarks}")


def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("LLM Evaluation & Testing Framework - Examples")
    print("=" * 60)
    
    # Example 1: Create test suite
    suite = example_create_test_suite()
    
    # Example 2: Run evaluation (may fail if system not initialized)
    results = example_run_evaluation(suite)
    
    # Example 3: Generate reports
    example_generate_reports(results)
    
    # Example 4: Advanced metrics
    example_advanced_metrics()
    
    # Example 5: Benchmark management
    example_benchmark_management()
    
    print("\n" + "=" * 60)
    print("Examples completed!")
    print("=" * 60)
    print("\nFor more information, see: app/evaluation/README.md")


if __name__ == "__main__":
    main()

