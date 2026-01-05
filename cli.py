"""
Command-line interface for LLM Evaluation & Testing Framework.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Optional
import logging

from app.evaluation.framework import (
    LLMEvaluator, TestSuite, TestCase, EvaluationMode
)
from app.evaluation.reporting import EvaluationReporter
from app.retrieval.vector_store import get_vector_store
from app.llm.qa_chain import QAChain
from app.ingestion.load_portfolios import PortfolioLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_test_suite(args):
    """Create a new test suite."""
    suite = TestSuite(
        name=args.name,
        description=args.description or ""
    )
    
    # Add test cases if provided
    if args.test_cases_file:
        with open(args.test_cases_file, 'r') as f:
            test_cases_data = json.load(f)
            for tc_data in test_cases_data:
                suite.add_test_case(TestCase.from_dict(tc_data))
    
    # Save suite
    output_path = Path(args.output) / f"{args.name}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    evaluator = LLMEvaluator()
    evaluator.save_test_suite(suite, output_path)
    
    print(f"Test suite '{args.name}' created and saved to {output_path}")
    print(f"  Test cases: {len(suite.test_cases)}")


def run_evaluation(args):
    """Run evaluation on a test suite."""
    # Load test suite
    suite_path = Path(args.suite)
    if not suite_path.exists():
        print(f"Error: Test suite file not found: {suite_path}")
        sys.exit(1)
    
    evaluator = LLMEvaluator()
    suite = evaluator.load_test_suite(suite_path)
    
    # Initialize QA chain
    print("Initializing QA chain...")
    vector_store = get_vector_store()
    portfolio_loader = PortfolioLoader()
    qa_chain = QAChain(vector_store=vector_store, portfolio_loader=portfolio_loader)
    
    evaluator.qa_chain = qa_chain
    evaluator.vector_store = vector_store
    
    # Run evaluation
    print(f"Running evaluation on '{suite.name}'...")
    results = evaluator.evaluate_test_suite(suite, save_results=True)
    
    # Generate reports
    if args.reports:
        print("Generating reports...")
        reporter = EvaluationReporter()
        reporter.generate_text_report(results)
        reporter.generate_html_report(results)
        reporter.generate_csv_report(results)
        
        if args.visualize:
            reporter.generate_visualizations(results)
    
    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Test Suite: {suite.name}")
    print(f"Test Cases: {results['num_test_cases']}")
    print("\nAggregate Metrics:")
    for metric, value in results['aggregate_metrics'].items():
        if isinstance(value, float):
            print(f"  {metric}: {value:.4f}")
        else:
            print(f"  {metric}: {value}")


def compare_evaluations(args):
    """Compare two evaluation results."""
    evaluator = LLMEvaluator()
    
    # Load both evaluations
    with open(args.eval1, 'r') as f:
        eval1 = json.load(f)
    
    with open(args.eval2, 'r') as f:
        eval2 = json.load(f)
    
    # Compare
    comparison = evaluator.compare_evaluations(eval1, eval2)
    
    # Generate report
    if args.report:
        reporter = EvaluationReporter()
        reporter.generate_comparison_report(comparison)
    
    # Print summary
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)
    print(f"Model 1: {comparison['evaluation1']}")
    print(f"Model 2: {comparison['evaluation2']}")
    print("\nMetric Comparisons:")
    for metric, comp in comparison['metric_comparisons'].items():
        val1 = comp['value1']
        val2 = comp['value2']
        diff = comp['difference']
        winner = comp['winner']
        print(f"\n{metric}:")
        print(f"  Model 1: {val1:.4f}")
        print(f"  Model 2: {val2:.4f}")
        print(f"  Difference: {diff:+.4f}")
        print(f"  Winner: {winner}")


def add_test_case(args):
    """Add a test case to an existing suite."""
    suite_path = Path(args.suite)
    if not suite_path.exists():
        print(f"Error: Test suite file not found: {suite_path}")
        sys.exit(1)
    
    evaluator = LLMEvaluator()
    suite = evaluator.load_test_suite(suite_path)
    
    # Create test case
    test_case = TestCase(
        id=args.id,
        question=args.question,
        expected_answer=args.expected_answer,
        expected_keywords=args.keywords.split(",") if args.keywords else [],
        expected_sources=args.sources.split(",") if args.sources else [],
        category=args.category or "general",
        difficulty=args.difficulty or "medium",
        metadata={}
    )
    
    suite.add_test_case(test_case)
    evaluator.save_test_suite(suite, suite_path)
    
    print(f"Test case '{args.id}' added to suite '{suite.name}'")


def list_suites(args):
    """List all test suites in a directory."""
    suite_dir = Path(args.directory)
    if not suite_dir.exists():
        print(f"Error: Directory not found: {suite_dir}")
        sys.exit(1)
    
    suite_files = list(suite_dir.glob("*.json"))
    
    if not suite_files:
        print(f"No test suites found in {suite_dir}")
        return
    
    print(f"\nTest Suites in {suite_dir}:")
    print("-" * 60)
    
    for suite_file in suite_files:
        try:
            evaluator = LLMEvaluator()
            suite = evaluator.load_test_suite(suite_file)
            print(f"\n{suite.name}")
            print(f"  File: {suite_file}")
            print(f"  Description: {suite.description}")
            print(f"  Test Cases: {len(suite.test_cases)}")
            print(f"  Created: {suite.created_at}")
        except Exception as e:
            print(f"\n{suite_file.name} (Error loading: {e})")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="LLM Evaluation & Testing Framework CLI"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")
    
    # Create test suite command
    create_parser = subparsers.add_parser("create-suite", help="Create a new test suite")
    create_parser.add_argument("--name", required=True, help="Test suite name")
    create_parser.add_argument("--description", help="Test suite description")
    create_parser.add_argument("--test-cases-file", help="JSON file with test cases")
    create_parser.add_argument("--output", default="test_suites", help="Output directory")
    create_parser.set_defaults(func=create_test_suite)
    
    # Run evaluation command
    eval_parser = subparsers.add_parser("evaluate", help="Run evaluation on a test suite")
    eval_parser.add_argument("--suite", required=True, help="Path to test suite JSON file")
    eval_parser.add_argument("--reports", action="store_true", help="Generate reports")
    eval_parser.add_argument("--visualize", action="store_true", help="Generate visualizations")
    eval_parser.set_defaults(func=run_evaluation)
    
    # Compare evaluations command
    compare_parser = subparsers.add_parser("compare", help="Compare two evaluation results")
    compare_parser.add_argument("--eval1", required=True, help="Path to first evaluation JSON")
    compare_parser.add_argument("--eval2", required=True, help="Path to second evaluation JSON")
    compare_parser.add_argument("--report", action="store_true", help="Generate comparison report")
    compare_parser.set_defaults(func=compare_evaluations)
    
    # Add test case command
    add_parser = subparsers.add_parser("add-test-case", help="Add a test case to a suite")
    add_parser.add_argument("--suite", required=True, help="Path to test suite JSON file")
    add_parser.add_argument("--id", required=True, help="Test case ID")
    add_parser.add_argument("--question", required=True, help="Test question")
    add_parser.add_argument("--expected-answer", help="Expected answer")
    add_parser.add_argument("--keywords", help="Comma-separated expected keywords")
    add_parser.add_argument("--sources", help="Comma-separated expected sources")
    add_parser.add_argument("--category", help="Test case category")
    add_parser.add_argument("--difficulty", choices=["easy", "medium", "hard"], help="Difficulty level")
    add_parser.set_defaults(func=add_test_case)
    
    # List suites command
    list_parser = subparsers.add_parser("list-suites", help="List all test suites")
    list_parser.add_argument("--directory", default="test_suites", help="Directory containing test suites")
    list_parser.set_defaults(func=list_suites)
    
    # Parse arguments
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Execute command
    try:
        args.func(args)
    except Exception as e:
        logger.error(f"Error executing command: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

