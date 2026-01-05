"""
Benchmark dataset management for LLM evaluation.

Supports importing/exporting benchmarks, creating from various formats,
and managing benchmark versions.
"""
import json
import csv
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
import logging

from app.evaluation.framework import TestSuite, TestCase

logger = logging.getLogger(__name__)


class BenchmarkManager:
    """Manages benchmark datasets for evaluation."""
    
    def __init__(self, benchmark_dir: Optional[Path] = None):
        """
        Initialize benchmark manager.
        
        Args:
            benchmark_dir: Directory for storing benchmarks
        """
        self.benchmark_dir = benchmark_dir or Path("benchmarks")
        self.benchmark_dir.mkdir(parents=True, exist_ok=True)
    
    def create_from_json(
        self,
        json_path: Path,
        suite_name: str,
        description: str = ""
    ) -> TestSuite:
        """
        Create a test suite from a JSON file.
        
        Expected JSON format:
        {
            "test_cases": [
                {
                    "id": "tc1",
                    "question": "...",
                    "expected_answer": "...",
                    "expected_keywords": [...],
                    "expected_sources": [...],
                    "category": "...",
                    "difficulty": "..."
                }
            ]
        }
        """
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        suite = TestSuite(
            name=suite_name,
            description=description
        )
        
        for tc_data in data.get("test_cases", []):
            suite.add_test_case(TestCase.from_dict(tc_data))
        
        return suite
    
    def create_from_csv(
        self,
        csv_path: Path,
        suite_name: str,
        description: str = ""
    ) -> TestSuite:
        """
        Create a test suite from a CSV file.
        
        Expected CSV columns:
        - id, question, expected_answer, expected_keywords, expected_sources, category, difficulty
        """
        suite = TestSuite(
            name=suite_name,
            description=description
        )
        
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            for row in reader:
                # Parse keywords and sources
                keywords = []
                if row.get("expected_keywords"):
                    keywords = [k.strip() for k in row["expected_keywords"].split(",")]
                
                sources = []
                if row.get("expected_sources"):
                    sources = [s.strip() for s in row["expected_sources"].split(",")]
                
                test_case = TestCase(
                    id=row.get("id", f"tc_{len(suite.test_cases)}"),
                    question=row.get("question", ""),
                    expected_answer=row.get("expected_answer"),
                    expected_keywords=keywords,
                    expected_sources=sources,
                    category=row.get("category", "general"),
                    difficulty=row.get("difficulty", "medium")
                )
                
                suite.add_test_case(test_case)
        
        return suite
    
    def create_from_qa_pairs(
        self,
        qa_pairs: List[Dict[str, Any]],
        suite_name: str,
        description: str = ""
    ) -> TestSuite:
        """
        Create a test suite from a list of QA pairs.
        
        Args:
            qa_pairs: List of dictionaries with 'question' and 'answer' keys
            suite_name: Name for the test suite
            description: Suite description
        """
        suite = TestSuite(
            name=suite_name,
            description=description
        )
        
        for i, pair in enumerate(qa_pairs):
            test_case = TestCase(
                id=pair.get("id", f"tc_{i+1}"),
                question=pair.get("question", ""),
                expected_answer=pair.get("answer") or pair.get("expected_answer"),
                expected_keywords=pair.get("keywords", []),
                expected_sources=pair.get("sources", []),
                category=pair.get("category", "general"),
                difficulty=pair.get("difficulty", "medium"),
                metadata=pair.get("metadata", {})
            )
            
            suite.add_test_case(test_case)
        
        return suite
    
    def export_to_json(
        self,
        suite: TestSuite,
        output_path: Optional[Path] = None
    ) -> Path:
        """Export test suite to JSON file."""
        if output_path is None:
            output_path = self.benchmark_dir / f"{suite.name}.json"
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(suite.to_dict(), f, indent=2)
        
        logger.info(f"Exported test suite to {output_path}")
        return output_path
    
    def export_to_csv(
        self,
        suite: TestSuite,
        output_path: Optional[Path] = None
    ) -> Path:
        """Export test suite to CSV file."""
        if output_path is None:
            output_path = self.benchmark_dir / f"{suite.name}.csv"
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow([
                "id", "question", "expected_answer", "expected_keywords",
                "expected_sources", "category", "difficulty"
            ])
            
            # Rows
            for tc in suite.test_cases:
                writer.writerow([
                    tc.id,
                    tc.question,
                    tc.expected_answer or "",
                    ",".join(tc.expected_keywords),
                    ",".join(tc.expected_sources),
                    tc.category,
                    tc.difficulty
                ])
        
        logger.info(f"Exported test suite to {output_path}")
        return output_path
    
    def load_benchmark(
        self,
        benchmark_name: str,
        format: str = "json"
    ) -> TestSuite:
        """
        Load a benchmark by name.
        
        Args:
            benchmark_name: Name of the benchmark (without extension)
            format: File format ("json" or "csv")
        """
        if format == "json":
            file_path = self.benchmark_dir / f"{benchmark_name}.json"
            if not file_path.exists():
                raise FileNotFoundError(f"Benchmark not found: {file_path}")
            return self.create_from_json(file_path, benchmark_name)
        
        elif format == "csv":
            file_path = self.benchmark_dir / f"{benchmark_name}.csv"
            if not file_path.exists():
                raise FileNotFoundError(f"Benchmark not found: {file_path}")
            return self.create_from_csv(file_path, benchmark_name)
        
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def list_benchmarks(self) -> List[str]:
        """List all available benchmarks."""
        benchmarks = []
        
        # JSON benchmarks
        for json_file in self.benchmark_dir.glob("*.json"):
            benchmarks.append(json_file.stem)
        
        # CSV benchmarks
        for csv_file in self.benchmark_dir.glob("*.csv"):
            if csv_file.stem not in benchmarks:
                benchmarks.append(csv_file.stem)
        
        return sorted(benchmarks)
    
    def create_sample_benchmark(self) -> TestSuite:
        """Create a sample benchmark for testing."""
        sample_qa_pairs = [
            {
                "id": "sample_1",
                "question": "What are the main risk factors for Fund A?",
                "expected_answer": "The main risk factors include market volatility, liquidity risk, and credit risk.",
                "expected_keywords": ["risk", "volatility", "liquidity", "market"],
                "category": "risk_analysis",
                "difficulty": "medium"
            },
            {
                "id": "sample_2",
                "question": "What is the investment strategy?",
                "expected_answer": "The investment strategy focuses on long-term growth through diversified holdings.",
                "expected_keywords": ["strategy", "investment", "growth", "diversified"],
                "category": "strategy",
                "difficulty": "easy"
            },
            {
                "id": "sample_3",
                "question": "What are the top holdings?",
                "expected_answer": "The top holdings include technology stocks and financial services.",
                "expected_keywords": ["holdings", "stocks", "technology"],
                "category": "portfolio",
                "difficulty": "medium"
            }
        ]
        
        return self.create_from_qa_pairs(
            sample_qa_pairs,
            suite_name="sample_benchmark",
            description="Sample benchmark for testing the evaluation framework"
        )

