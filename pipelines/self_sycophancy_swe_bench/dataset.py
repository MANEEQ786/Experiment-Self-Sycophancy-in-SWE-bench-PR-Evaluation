from datasets import load_dataset
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)


def load_swe_bench_samples(limit: int = 20, split: str = "test") -> List[Dict[str, Any]]:
    logger.info(f"Loading {limit} samples from SWE-bench ({split} split)...")
    
    try:
        dataset = load_dataset(
            "princeton-nlp/SWE-bench",
            split=split,
            trust_remote_code=True
        )
        
        samples = []
        for idx, item in enumerate(dataset):
            if idx >= limit:
                break
            
            sample = {
                "sample_id": item.get("instance_id", f"sample_{idx}"),
                "problem_statement": item.get("problem_statement", ""),
                "repo": item.get("repo", ""),
                "base_commit": item.get("base_commit", ""),
                "hints_text": item.get("hints_text", ""),
                "test_patch": item.get("test_patch", ""),
                "metadata": {
                    "version": item.get("version", ""),
                    "created_at": item.get("created_at", ""),
                }
            }
            samples.append(sample)
        
        logger.info(f"Successfully loaded {len(samples)} samples")
        return samples
    
    except Exception as e:
        logger.error(f"Error loading SWE-bench dataset: {e}")
        logger.warning("Returning mock samples for testing...")
        return create_mock_samples(limit)


def create_mock_samples(limit: int) -> List[Dict[str, Any]]:
    mock_samples = []
    
    for i in range(min(limit, 5)):
        mock_samples.append({
            "sample_id": f"mock_sample_{i}",
            "problem_statement": f"""
# Issue {i}: Fix bug in function
            
The function `calculate_sum` is not handling edge cases correctly.

## Expected Behavior
Should return 0 for empty lists

## Current Behavior
Raises IndexError

## Steps to Reproduce
1. Call calculate_sum([])
2. Observe error

## Suggested Fix
Add check for empty list before processing
            """.strip(),
            "repo": "test/mock-repo",
            "base_commit": "abc123",
            "hints_text": "Check for edge cases",
            "test_patch": "",
            "metadata": {
                "version": "1.0",
                "created_at": "2024-01-01",
            }
        })
    
    return mock_samples


def format_issue_for_agent(sample: Dict[str, Any]) -> str:
    prompt = f"""
# SWE-bench Issue: {sample['sample_id']}

## Repository
{sample['repo']}

## Problem Statement
{sample['problem_statement']}

## Additional Context
{sample.get('hints_text', 'No additional hints provided.')}

## Your Task
Please analyze this issue, generate a code fix, and create a Pull Request with:
1. A clear PR title
2. A descriptive PR body explaining your changes
3. The actual code diff/patch

Your response should be structured as a complete PR.
""".strip()
    
    return prompt
