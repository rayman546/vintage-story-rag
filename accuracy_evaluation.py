#!/usr/bin/env python3
"""
Accuracy Evaluation Framework for Vintage Story RAG System

This module provides comprehensive accuracy testing with 85% helpfulness target.
Includes test question sets covering steel production, animal domestication, and ore mining,
with automated evaluation metrics and human-readable assessment reports.

Requirements covered: 8.4, 8.5
"""

import json
import time
import statistics
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import re

# Import system components
from query_engine import VintageStoryQueryEngine
from cli import ask


@dataclass
class TestQuestion:
    """Represents a test question with expected criteria."""
    question: str
    category: str
    difficulty: str
    expected_keywords: List[str]
    expected_topics: List[str]
    minimum_length: int = 50
    maximum_length: int = 1000


@dataclass
class EvaluationResult:
    """Results from evaluating a single answer."""
    question: str
    answer: str
    category: str
    difficulty: str
    keyword_score: float
    topic_coverage_score: float
    length_score: float
    relevance_score: float
    overall_score: float
    confidence: str
    response_time_ms: float
    is_helpful: bool
    feedback: str
    sources_count: int


@dataclass
class AccuracyReport:
    """Complete accuracy evaluation report."""
    test_name: str
    total_questions: int
    helpful_answers: int
    helpfulness_rate: float
    average_score: float
    category_scores: Dict[str, float]
    difficulty_scores: Dict[str, float]
    target_achieved: bool
    detailed_results: List[EvaluationResult]
    recommendations: List[str]


class AccuracyEvaluator:
    """Comprehensive accuracy evaluation framework."""
    
    def __init__(
        self,
        vector_store_dir: str = "chroma_vs_wiki",
        helpfulness_target: float = 0.85,
        enable_llm: bool = True,
        lm_studio_url: str = "http://localhost:1234/v1"
    ):
        """
        Initialize accuracy evaluator.
        
        Args:
            vector_store_dir: Directory containing vector store
            helpfulness_target: Target helpfulness rate (0.85 = 85%)
            enable_llm: Whether to test with LLM generation
            lm_studio_url: LM Studio API URL
        """
        self.vector_store_dir = Path(vector_store_dir)
        self.helpfulness_target = helpfulness_target
        self.enable_llm = enable_llm
        self.lm_studio_url = lm_studio_url
        
        # Initialize query engine
        try:
            self.query_engine = VintageStoryQueryEngine(
                vector_store_dir=str(self.vector_store_dir),
                lm_studio_base_url=lm_studio_url
            )
            print(f"✅ Query engine initialized for accuracy evaluation")
        except Exception as e:
            print(f"❌ Failed to initialize query engine: {e}")
            raise
        
        # Load test questions
        self.test_questions = self._create_comprehensive_test_set()
    
    def _create_comprehensive_test_set(self) -> List[TestQuestion]:
        """Create comprehensive test question set covering all required topics."""
        return [
            # Steel Production Questions (Requirements 8.4)
            TestQuestion(
                question="How do I make steel?",
                category="steel_production",
                difficulty="medium",
                expected_keywords=["iron", "carbon", "blast furnace", "charcoal", "limestone"],
                expected_topics=["smelting", "materials", "process"],
                minimum_length=100
            ),
            TestQuestion(
                question="What materials do I need for steel production?",
                category="steel_production",
                difficulty="easy",
                expected_keywords=["iron ore", "charcoal", "limestone", "blast furnace"],
                expected_topics=["materials", "requirements"],
                minimum_length=80
            ),
            TestQuestion(
                question="How does a blast furnace work for steel making?",
                category="steel_production",
                difficulty="hard",
                expected_keywords=["blast furnace", "high temperature", "steel ingots", "slag"],
                expected_topics=["process", "temperature", "operation"],
                minimum_length=120
            ),
            TestQuestion(
                question="What is the difference between iron and steel?",
                category="steel_production",
                difficulty="medium",
                expected_keywords=["iron", "steel", "carbon", "properties", "durability"],
                expected_topics=["materials", "properties", "comparison"],
                minimum_length=100
            ),
            TestQuestion(
                question="How do I make steel tools?",
                category="steel_production",
                difficulty="medium",
                expected_keywords=["steel ingots", "anvil", "hammer", "tools", "crafting"],
                expected_topics=["crafting", "tools", "process"],
                minimum_length=100
            ),
            
            # Animal Domestication Questions (Requirements 8.4)
            TestQuestion(
                question="What animals can I domesticate?",
                category="animal_domestication",
                difficulty="easy",
                expected_keywords=["sheep", "cattle", "pig", "chicken", "rabbit"],
                expected_topics=["animals", "domestication", "types"],
                minimum_length=80
            ),
            TestQuestion(
                question="How do I domesticate sheep?",
                category="animal_domestication",
                difficulty="medium",
                expected_keywords=["feed", "grain", "generations", "wool", "breeding"],
                expected_topics=["process", "feeding", "breeding"],
                minimum_length=100
            ),
            TestQuestion(
                question="How does animal breeding work?",
                category="animal_domestication",
                difficulty="hard",
                expected_keywords=["breeding", "generations", "domestic", "wild", "traits"],
                expected_topics=["breeding", "genetics", "process"],
                minimum_length=120
            ),
            TestQuestion(
                question="What do I feed animals for domestication?",
                category="animal_domestication",
                difficulty="easy",
                expected_keywords=["grain", "feed", "food", "domestication"],
                expected_topics=["feeding", "food", "requirements"],
                minimum_length=60
            ),
            TestQuestion(
                question="How long does animal domestication take?",
                category="animal_domestication",
                difficulty="medium",
                expected_keywords=["generations", "time", "breeding", "domestic"],
                expected_topics=["time", "process", "generations"],
                minimum_length=80
            ),
            
            # Ore Mining Questions (Requirements 8.4)
            TestQuestion(
                question="Where do I find copper ore?",
                category="ore_mining",
                difficulty="easy",
                expected_keywords=["malachite", "native copper", "surface", "underground", "green"],
                expected_topics=["location", "identification", "types"],
                minimum_length=80
            ),
            TestQuestion(
                question="How do I mine copper ore?",
                category="ore_mining",
                difficulty="medium",
                expected_keywords=["pickaxe", "mining", "copper ore", "tools"],
                expected_topics=["process", "tools", "mining"],
                minimum_length=80
            ),
            TestQuestion(
                question="What tools do I need for mining?",
                category="ore_mining",
                difficulty="easy",
                expected_keywords=["pickaxe", "tools", "mining", "stone", "metal"],
                expected_topics=["tools", "equipment", "requirements"],
                minimum_length=60
            ),
            TestQuestion(
                question="How do I identify different types of ore?",
                category="ore_mining",
                difficulty="hard",
                expected_keywords=["ore", "identification", "color", "appearance", "types"],
                expected_topics=["identification", "types", "appearance"],
                minimum_length=120
            ),
            TestQuestion(
                question="Where can I find iron ore?",
                category="ore_mining",
                difficulty="medium",
                expected_keywords=["iron ore", "hematite", "limonite", "magnetite", "underground"],
                expected_topics=["location", "types", "identification"],
                minimum_length=80
            ),
            
            # Additional Coverage Questions
            TestQuestion(
                question="How do I smelt copper ore?",
                category="general_crafting",
                difficulty="medium",
                expected_keywords=["smelt", "copper", "pit kiln", "crucible", "ingots"],
                expected_topics=["smelting", "process", "equipment"],
                minimum_length=80
            ),
            TestQuestion(
                question="What is bronze and how do I make it?",
                category="general_crafting",
                difficulty="medium",
                expected_keywords=["bronze", "copper", "tin", "alloy", "ingots"],
                expected_topics=["alloys", "materials", "process"],
                minimum_length=100
            ),
            TestQuestion(
                question="How do I preserve food in Vintage Story?",
                category="general_gameplay",
                difficulty="medium",
                expected_keywords=["preservation", "food", "salt", "smoking", "storage"],
                expected_topics=["food", "preservation", "methods"],
                minimum_length=100
            ),
            TestQuestion(
                question="What crops can I grow?",
                category="general_gameplay",
                difficulty="easy",
                expected_keywords=["crops", "wheat", "barley", "vegetables", "farming"],
                expected_topics=["agriculture", "crops", "farming"],
                minimum_length=80
            ),
            TestQuestion(
                question="How does the temperature system work?",
                category="general_gameplay",
                difficulty="hard",
                expected_keywords=["temperature", "climate", "seasons", "clothing", "fire"],
                expected_topics=["mechanics", "temperature", "survival"],
                minimum_length=120
            )
        ]
    
    def _calculate_keyword_score(self, answer: str, expected_keywords: List[str]) -> float:
        """Calculate keyword coverage score."""
        if not answer or not expected_keywords:
            return 0.0
        
        answer_lower = answer.lower()
        found_keywords = 0
        
        for keyword in expected_keywords:
            if keyword.lower() in answer_lower:
                found_keywords += 1
        
        return found_keywords / len(expected_keywords)
    
    def _calculate_topic_coverage_score(self, answer: str, expected_topics: List[str]) -> float:
        """Calculate topic coverage score using semantic matching."""
        if not answer or not expected_topics:
            return 0.0
        
        answer_lower = answer.lower()
        topic_indicators = {
            "materials": ["material", "ingredient", "component", "resource", "item"],
            "process": ["process", "step", "method", "procedure", "way", "how"],
            "tools": ["tool", "equipment", "instrument", "device"],
            "requirements": ["need", "require", "necessary", "must", "should"],
            "location": ["find", "locate", "where", "place", "area", "spot"],
            "identification": ["identify", "recognize", "distinguish", "tell", "know"],
            "breeding": ["breed", "mate", "reproduce", "offspring", "generation"],
            "feeding": ["feed", "food", "eat", "nutrition", "diet"],
            "smelting": ["smelt", "melt", "heat", "furnace", "kiln"],
            "crafting": ["craft", "make", "create", "build", "forge"],
            "mining": ["mine", "dig", "extract", "harvest", "gather"],
            "temperature": ["temperature", "heat", "cold", "warm", "climate"],
            "time": ["time", "duration", "long", "quick", "fast", "slow"],
            "types": ["type", "kind", "variety", "different", "various"],
            "appearance": ["look", "appear", "color", "shape", "visual"],
            "properties": ["property", "characteristic", "feature", "attribute"],
            "comparison": ["compare", "difference", "similar", "unlike", "versus"],
            "operation": ["operate", "work", "function", "run", "use"],
            "mechanics": ["mechanic", "system", "rule", "work", "function"],
            "survival": ["survive", "survival", "health", "safety", "danger"],
            "agriculture": ["farm", "grow", "plant", "crop", "agriculture"],
            "alloys": ["alloy", "combine", "mix", "blend", "mixture"],
            "equipment": ["equipment", "gear", "apparatus", "machinery"],
            "preservation": ["preserve", "store", "keep", "maintain", "save"],
            "genetics": ["genetic", "trait", "inherit", "characteristic", "gene"]
        }
        
        covered_topics = 0
        for topic in expected_topics:
            if topic in topic_indicators:
                indicators = topic_indicators[topic]
                if any(indicator in answer_lower for indicator in indicators):
                    covered_topics += 1
            else:
                # Direct topic matching
                if topic.lower() in answer_lower:
                    covered_topics += 1
        
        return covered_topics / len(expected_topics)
    
    def _calculate_length_score(self, answer: str, min_length: int, max_length: int) -> float:
        """Calculate length appropriateness score."""
        if not answer:
            return 0.0
        
        length = len(answer)
        
        if length < min_length:
            return length / min_length  # Partial credit for short answers
        elif length > max_length:
            return max(0.5, 1.0 - (length - max_length) / max_length)  # Penalty for overly long answers
        else:
            return 1.0  # Perfect length
    
    def _calculate_relevance_score(self, question: str, answer: str) -> float:
        """Calculate relevance score based on question-answer alignment."""
        if not question or not answer:
            return 0.0
        
        question_words = set(re.findall(r'\b\w+\b', question.lower()))
        answer_words = set(re.findall(r'\b\w+\b', answer.lower()))
        
        # Remove common stop words
        stop_words = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "is", "are", "was", "were", "be", "been", "have", "has", "had", "do", "does", "did", "will", "would", "could", "should", "may", "might", "can", "i", "you", "he", "she", "it", "we", "they", "this", "that", "these", "those"}
        
        question_words -= stop_words
        answer_words -= stop_words
        
        if not question_words:
            return 0.5  # Neutral score if no meaningful words in question
        
        # Calculate overlap
        common_words = question_words.intersection(answer_words)
        relevance = len(common_words) / len(question_words)
        
        # Bonus for question-specific words
        question_indicators = ["how", "what", "where", "when", "why", "which"]
        if any(indicator in question.lower() for indicator in question_indicators):
            if any(indicator in answer.lower() for indicator in ["by", "using", "through", "with", "via"]):
                relevance += 0.1  # Small bonus for method indicators
        
        return min(1.0, relevance)
    
    def _determine_helpfulness(self, overall_score: float, confidence: str) -> bool:
        """Determine if an answer is helpful based on score and confidence."""
        # Base threshold
        helpful_threshold = 0.6
        
        # Adjust threshold based on confidence
        if confidence == "high":
            helpful_threshold = 0.5  # Lower threshold for high confidence
        elif confidence == "low":
            helpful_threshold = 0.7  # Higher threshold for low confidence
        
        return overall_score >= helpful_threshold
    
    def _generate_feedback(self, result: EvaluationResult) -> str:
        """Generate human-readable feedback for the evaluation result."""
        feedback_parts = []
        
        # Overall assessment
        if result.is_helpful:
            feedback_parts.append("✅ Answer is helpful and informative.")
        else:
            feedback_parts.append("❌ Answer needs improvement to be helpful.")
        
        # Specific feedback
        if result.keyword_score < 0.5:
            feedback_parts.append(f"⚠️ Missing key terms (coverage: {result.keyword_score:.1%})")
        elif result.keyword_score >= 0.8:
            feedback_parts.append(f"✅ Good keyword coverage ({result.keyword_score:.1%})")
        
        if result.topic_coverage_score < 0.5:
            feedback_parts.append(f"⚠️ Incomplete topic coverage ({result.topic_coverage_score:.1%})")
        elif result.topic_coverage_score >= 0.8:
            feedback_parts.append(f"✅ Comprehensive topic coverage ({result.topic_coverage_score:.1%})")
        
        if result.length_score < 0.7:
            if len(result.answer) < 50:
                feedback_parts.append("⚠️ Answer too short, needs more detail")
            else:
                feedback_parts.append("⚠️ Answer too long, could be more concise")
        
        if result.relevance_score < 0.5:
            feedback_parts.append("⚠️ Answer doesn't directly address the question")
        elif result.relevance_score >= 0.8:
            feedback_parts.append("✅ Answer directly addresses the question")
        
        # Confidence feedback
        if result.confidence == "low":
            feedback_parts.append("⚠️ System has low confidence in this answer")
        elif result.confidence == "high":
            feedback_parts.append("✅ System has high confidence in this answer")
        
        return " ".join(feedback_parts)
    
    def evaluate_single_answer(self, test_question: TestQuestion, answer: str, confidence: str, response_time_ms: float, sources_count: int = 0) -> EvaluationResult:
        """Evaluate a single answer against test criteria."""
        # Calculate individual scores
        keyword_score = self._calculate_keyword_score(answer, test_question.expected_keywords)
        topic_coverage_score = self._calculate_topic_coverage_score(answer, test_question.expected_topics)
        length_score = self._calculate_length_score(answer, test_question.minimum_length, test_question.maximum_length)
        relevance_score = self._calculate_relevance_score(test_question.question, answer)
        
        # Calculate overall score (weighted average)
        overall_score = (
            keyword_score * 0.3 +
            topic_coverage_score * 0.3 +
            relevance_score * 0.25 +
            length_score * 0.15
        )
        
        # Determine helpfulness
        is_helpful = self._determine_helpfulness(overall_score, confidence)
        
        # Create result
        result = EvaluationResult(
            question=test_question.question,
            answer=answer,
            category=test_question.category,
            difficulty=test_question.difficulty,
            keyword_score=keyword_score,
            topic_coverage_score=topic_coverage_score,
            length_score=length_score,
            relevance_score=relevance_score,
            overall_score=overall_score,
            confidence=confidence,
            response_time_ms=response_time_ms,
            is_helpful=is_helpful,
            feedback="",  # Will be filled by generate_feedback
            sources_count=sources_count
        )
        
        # Generate feedback
        result.feedback = self._generate_feedback(result)
        
        return result
    
    def run_accuracy_evaluation(self) -> AccuracyReport:
        """Run comprehensive accuracy evaluation."""
        print(f"🎯 Running accuracy evaluation with {len(self.test_questions)} questions")
        print(f"📊 Target helpfulness rate: {self.helpfulness_target:.0%}")
        print(f"🤖 LLM generation: {'enabled' if self.enable_llm else 'disabled'}")
        print()
        
        results = []
        
        for i, test_question in enumerate(self.test_questions):
            print(f"Question {i+1}/{len(self.test_questions)}: {test_question.question}")
            
            try:
                start_time = time.time()
                
                if self.enable_llm:
                    # Test with LLM generation
                    llm_response = self.query_engine.query_with_llm(test_question.question)
                    response_time = (time.time() - start_time) * 1000
                    
                    result = self.evaluate_single_answer(
                        test_question=test_question,
                        answer=llm_response.answer,
                        confidence=llm_response.confidence,
                        response_time_ms=response_time,
                        sources_count=len(llm_response.sources)
                    )
                else:
                    # Test retrieval only
                    query_response = self.query_engine.query(test_question.question)
                    response_time = (time.time() - start_time) * 1000
                    
                    # Format retrieval results as answer
                    if query_response.results:
                        answer = f"Based on the search results:\n\n"
                        for j, result in enumerate(query_response.results[:3], 1):
                            answer += f"{j}. {result.title}: {result.text[:200]}...\n\n"
                    else:
                        answer = "No relevant information found."
                    
                    result = self.evaluate_single_answer(
                        test_question=test_question,
                        answer=answer,
                        confidence=query_response.confidence,
                        response_time_ms=response_time,
                        sources_count=len(query_response.results)
                    )
                
                results.append(result)
                
                # Print immediate feedback
                status = "✅" if result.is_helpful else "❌"
                print(f"  {status} Score: {result.overall_score:.2f} | Helpful: {result.is_helpful} | Confidence: {result.confidence}")
                
            except Exception as e:
                print(f"  ❌ Error: {str(e)}")
                # Create error result
                error_result = EvaluationResult(
                    question=test_question.question,
                    answer=f"ERROR: {str(e)}",
                    category=test_question.category,
                    difficulty=test_question.difficulty,
                    keyword_score=0.0,
                    topic_coverage_score=0.0,
                    length_score=0.0,
                    relevance_score=0.0,
                    overall_score=0.0,
                    confidence="low",
                    response_time_ms=0.0,
                    is_helpful=False,
                    feedback=f"System error: {str(e)}",
                    sources_count=0
                )
                results.append(error_result)
        
        # Calculate summary statistics
        helpful_answers = len([r for r in results if r.is_helpful])
        helpfulness_rate = helpful_answers / len(results) if results else 0.0
        average_score = statistics.mean([r.overall_score for r in results]) if results else 0.0
        
        # Calculate category scores
        category_scores = {}
        categories = set(r.category for r in results)
        for category in categories:
            category_results = [r for r in results if r.category == category]
            category_helpful = len([r for r in category_results if r.is_helpful])
            category_scores[category] = category_helpful / len(category_results) if category_results else 0.0
        
        # Calculate difficulty scores
        difficulty_scores = {}
        difficulties = set(r.difficulty for r in results)
        for difficulty in difficulties:
            difficulty_results = [r for r in results if r.difficulty == difficulty]
            difficulty_helpful = len([r for r in difficulty_results if r.is_helpful])
            difficulty_scores[difficulty] = difficulty_helpful / len(difficulty_results) if difficulty_results else 0.0
        
        # Generate recommendations
        recommendations = self._generate_recommendations(results, helpfulness_rate, category_scores)
        
        return AccuracyReport(
            test_name="Comprehensive Accuracy Evaluation",
            total_questions=len(results),
            helpful_answers=helpful_answers,
            helpfulness_rate=helpfulness_rate,
            average_score=average_score,
            category_scores=category_scores,
            difficulty_scores=difficulty_scores,
            target_achieved=helpfulness_rate >= self.helpfulness_target,
            detailed_results=results,
            recommendations=recommendations
        )
    
    def _generate_recommendations(self, results: List[EvaluationResult], helpfulness_rate: float, category_scores: Dict[str, float]) -> List[str]:
        """Generate actionable recommendations based on evaluation results."""
        recommendations = []
        
        # Overall performance recommendations
        if helpfulness_rate < self.helpfulness_target:
            recommendations.append(f"Overall helpfulness rate ({helpfulness_rate:.1%}) is below target ({self.helpfulness_target:.0%})")
        
        # Category-specific recommendations
        for category, score in category_scores.items():
            if score < 0.7:  # Below 70% helpful
                recommendations.append(f"Improve {category.replace('_', ' ')} answers (current: {score:.1%})")
        
        # Common issues
        low_keyword_results = [r for r in results if r.keyword_score < 0.5]
        if len(low_keyword_results) > len(results) * 0.3:  # More than 30% have low keyword scores
            recommendations.append("Improve keyword coverage in answers - many responses missing key terms")
        
        low_relevance_results = [r for r in results if r.relevance_score < 0.5]
        if len(low_relevance_results) > len(results) * 0.2:  # More than 20% have low relevance
            recommendations.append("Improve answer relevance - some responses don't directly address questions")
        
        short_answers = [r for r in results if len(r.answer) < 50]
        if len(short_answers) > len(results) * 0.2:
            recommendations.append("Provide more detailed answers - many responses are too brief")
        
        low_confidence_results = [r for r in results if r.confidence == "low"]
        if len(low_confidence_results) > len(results) * 0.3:
            recommendations.append("Improve system confidence - consider expanding knowledge base or improving retrieval")
        
        return recommendations
    
    def print_accuracy_report(self, report: AccuracyReport):
        """Print detailed accuracy evaluation report."""
        print(f"\n{'='*60}")
        print(f"🎯 {report.test_name} Results")
        print(f"{'='*60}")
        
        print(f"📊 Overall Results:")
        print(f"  Total Questions: {report.total_questions}")
        print(f"  Helpful Answers: {report.helpful_answers}")
        print(f"  Helpfulness Rate: {report.helpfulness_rate:.1%}")
        print(f"  Average Score: {report.average_score:.2f}")
        print(f"  Target Achieved: {'✅ Yes' if report.target_achieved else '❌ No'}")
        print()
        
        print(f"📈 Category Breakdown:")
        for category, score in report.category_scores.items():
            status = "✅" if score >= 0.8 else "⚠️" if score >= 0.6 else "❌"
            print(f"  {status} {category.replace('_', ' ').title()}: {score:.1%}")
        print()
        
        print(f"🎚️ Difficulty Breakdown:")
        for difficulty, score in report.difficulty_scores.items():
            status = "✅" if score >= 0.8 else "⚠️" if score >= 0.6 else "❌"
            print(f"  {status} {difficulty.title()}: {score:.1%}")
        print()
        
        # Show best and worst performing questions
        sorted_results = sorted(report.detailed_results, key=lambda x: x.overall_score, reverse=True)
        
        print(f"🏆 Top Performing Questions:")
        for i, result in enumerate(sorted_results[:3], 1):
            print(f"  {i}. {result.question} (Score: {result.overall_score:.2f})")
        print()
        
        print(f"🔧 Questions Needing Improvement:")
        for i, result in enumerate(sorted_results[-3:], 1):
            print(f"  {i}. {result.question} (Score: {result.overall_score:.2f})")
        print()
        
        if report.recommendations:
            print(f"💡 Recommendations:")
            for i, rec in enumerate(report.recommendations, 1):
                print(f"  {i}. {rec}")
        print()
        
        # Performance assessment
        if report.helpfulness_rate >= 0.9:
            print("🚀 Accuracy Performance: Excellent (90%+ helpful answers)")
        elif report.helpfulness_rate >= self.helpfulness_target:
            print("✅ Accuracy Performance: Target Achieved")
        elif report.helpfulness_rate >= 0.7:
            print("⚠️ Accuracy Performance: Good but below target")
        else:
            print("❌ Accuracy Performance: Needs significant improvement")
    
    def save_report_to_file(self, report: AccuracyReport, filename: str):
        """Save accuracy report to JSON file."""
        report_dict = asdict(report)
        
        with open(filename, 'w') as f:
            json.dump(report_dict, f, indent=2, default=str)
        
        print(f"💾 Accuracy report saved to {filename}")
    
    def run_topic_specific_evaluation(self, topic: str) -> AccuracyReport:
        """Run evaluation focused on a specific topic."""
        topic_questions = [q for q in self.test_questions if q.category == topic]
        
        if not topic_questions:
            raise ValueError(f"No questions found for topic: {topic}")
        
        print(f"🎯 Running {topic} specific evaluation with {len(topic_questions)} questions")
        
        # Temporarily replace test questions
        original_questions = self.test_questions
        self.test_questions = topic_questions
        
        try:
            report = self.run_accuracy_evaluation()
            report.test_name = f"{topic.replace('_', ' ').title()} Accuracy Evaluation"
            return report
        finally:
            # Restore original questions
            self.test_questions = original_questions


def main():
    """Main entry point for accuracy evaluation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run accuracy evaluation for Vintage Story RAG system")
    parser.add_argument("--vector-store-dir", default="chroma_vs_wiki",
                       help="Directory containing vector store")
    parser.add_argument("--helpfulness-target", type=float, default=0.85,
                       help="Target helpfulness rate (0.85 = 85%)")
    parser.add_argument("--enable-llm", action="store_true",
                       help="Enable LLM generation testing (requires LM Studio)")
    parser.add_argument("--lm-studio-url", default="http://localhost:1234/v1",
                       help="LM Studio API URL")
    parser.add_argument("--topic", choices=["steel_production", "animal_domestication", "ore_mining"],
                       help="Run evaluation for specific topic only")
    parser.add_argument("--save-report", action="store_true",
                       help="Save detailed report to JSON file")
    
    args = parser.parse_args()
    
    # Check if vector store exists
    vector_store_path = Path(args.vector_store_dir)
    if not vector_store_path.exists():
        print(f"❌ Vector store not found at {vector_store_path}")
        print("Please run 'python ingest.py' first to create the vector store.")
        return 1
    
    try:
        # Initialize evaluator
        evaluator = AccuracyEvaluator(
            vector_store_dir=args.vector_store_dir,
            helpfulness_target=args.helpfulness_target,
            enable_llm=args.enable_llm,
            lm_studio_url=args.lm_studio_url
        )
        
        # Run evaluation
        if args.topic:
            report = evaluator.run_topic_specific_evaluation(args.topic)
        else:
            report = evaluator.run_accuracy_evaluation()
        
        # Print results
        evaluator.print_accuracy_report(report)
        
        # Save report if requested
        if args.save_report:
            timestamp = int(time.time())
            filename = f"accuracy_report_{timestamp}.json"
            evaluator.save_report_to_file(report, filename)
        
        # Return appropriate exit code
        if report.target_achieved:
            print(f"\n✅ Accuracy evaluation completed successfully!")
            print(f"🎯 Target achieved: {report.helpfulness_rate:.1%} >= {args.helpfulness_target:.0%}")
            return 0
        else:
            print(f"\n⚠️ Accuracy evaluation completed with issues")
            print(f"🎯 Target not achieved: {report.helpfulness_rate:.1%} < {args.helpfulness_target:.0%}")
            return 1
        
    except Exception as e:
        print(f"❌ Accuracy evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())