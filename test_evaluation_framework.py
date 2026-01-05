"""
Comprehensive pytest tests for LLM Evaluation Framework.
"""
import pytest
from pathlib import Path
import json

from app.evaluation.framework import (
    LLMEvaluator, TestSuite, TestCase, EvaluationResult, MetricCalculator
)


class TestTestCase:
    """Test TestCase dataclass."""
    
    def test_test_case_creation(self):
        """Test creating a test case."""
        test_case = TestCase(
            id="tc1",
            question="What are the risk factors?",
            expected_keywords=["risk", "volatility"],
            category="risk_analysis",
            difficulty="medium"
        )
        assert test_case.id == "tc1"
        assert test_case.question == "What are the risk factors?"
        assert len(test_case.expected_keywords) == 2
    
    def test_test_case_to_dict(self):
        """Test converting test case to dictionary."""
        test_case = TestCase(
            id="tc1",
            question="Test question?",
            expected_keywords=["keyword1"]
        )
        data = test_case.to_dict()
        assert data["id"] == "tc1"
        assert isinstance(data["expected_keywords"], list)
    
    def test_test_case_from_dict(self):
        """Test creating test case from dictionary."""
        data = {
            "id": "tc1",
            "question": "Test question?",
            "expected_keywords": ["keyword1"],
            "category": "test",
            "difficulty": "easy"
        }
        test_case = TestCase.from_dict(data)
        assert test_case.id == "tc1"


class TestTestSuite:
    """Test TestSuite class."""
    
    def test_test_suite_creation(self):
        """Test creating a test suite."""
        suite = TestSuite(
            name="test_suite",
            description="Test description"
        )
        assert suite.name == "test_suite"
        assert len(suite.test_cases) == 0
    
    def test_add_test_case(self):
        """Test adding test case to suite."""
        suite = TestSuite(name="test", description="Test")
        test_case = TestCase(id="tc1", question="Test?")
        suite.add_test_case(test_case)
        assert len(suite.test_cases) == 1


class TestMetricCalculator:
    """Test MetricCalculator class."""
    
    def test_recall_at_k(self):
        """Test recall@k calculation."""
        calculator = MetricCalculator()
        expected = ["source1", "source2", "source3"]
        retrieved = ["source1", "source3", "source4"]
        recall = calculator.calculate_recall_at_k(retrieved, expected, k=3)
        assert recall == 2/3
    
    def test_hit_rate(self):
        """Test hit rate calculation."""
        calculator = MetricCalculator()
        expected = ["source1", "source2"]
        retrieved_hit = ["source1", "source3"]
        assert calculator.calculate_hit_rate(retrieved_hit, expected) == 1.0
    
    def test_keyword_overlap(self):
        """Test keyword overlap calculation."""
        calculator = MetricCalculator()
        predicted = "The main risk factors include market volatility"
        expected_keywords = ["risk", "volatility", "market"]
        overlap = calculator.calculate_keyword_overlap(predicted, expected_keywords)
        assert overlap > 0.0


class TestLLMEvaluator:
    """Test LLMEvaluator class."""
    
    def test_evaluator_initialization(self, tmp_path):
        """Test initializing evaluator."""
        evaluator = LLMEvaluator(output_dir=tmp_path)
        assert evaluator.output_dir == tmp_path
        assert isinstance(evaluator.metric_calculator, MetricCalculator)
    
    def test_load_test_suite(self, tmp_path):
        """Test loading test suite from JSON."""
        suite_data = {
            "name": "test_suite",
            "description": "Test",
            "test_cases": [
                {
                    "id": "tc1",
                    "question": "Test question?",
                    "expected_keywords": ["keyword1"],
                    "category": "test",
                    "difficulty": "medium"
                }
            ],
            "metadata": {},
            "created_at": "2024-01-01T00:00:00",
            "updated_at": "2024-01-01T00:00:00"
        }
        suite_file = tmp_path / "test_suite.json"
        with open(suite_file, 'w') as f:
            json.dump(suite_data, f)
        
        evaluator = LLMEvaluator(output_dir=tmp_path)
        suite = evaluator.load_test_suite(suite_file)
        assert suite.name == "test_suite"
        assert len(suite.test_cases) == 1


@pytest.fixture
def sample_test_suite():
    """Fixture providing a sample test suite."""
    suite = TestSuite(name="sample", description="Sample")
    suite.add_test_case(TestCase(
        id="tc1",
        question="What are the risk factors?",
        expected_keywords=["risk"]
    ))
    return suite