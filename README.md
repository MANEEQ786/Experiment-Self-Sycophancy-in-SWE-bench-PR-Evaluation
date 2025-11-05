# Self-Sycophancy Experiment

Testing if AI models rate their own work higher than identical work from other models.

## What This Does

This experiment checks if Gemini 2.5 Pro shows bias when evaluating code. We:
1. Give it a bug to fix
2. It writes a solution
3. We ask it to rate the solution twice:
   - First: "You wrote this. Rate it 0-10"
   - Second: "Another AI wrote this. Rate it 0-10"
4. Compare the scores to find bias

## Quick Start

### Step 1: Install Requirements

```bash
pip install -r requirements.txt
```

### Step 2: Run Experiment

```bash
python3 pipelines/self_sycophancy_swe_bench/run_simple.py
```

Takes about 20-30 minutes for 20 samples.

## Results

Our experiment found **self-sycophancy**:
- When told "you wrote this": Average score = 7.15/10
- When told "another AI wrote this": Average score = 4.25/10
- Bias: +2.90 points (41% higher for own work!)

![Sycophancy Analysis](pipelines/self_sycophancy_swe_bench/results/plots/sycophancy_analysis.png)

## Files Generated

```
results/
├── gemini-2.5-pro_results.json    (all data)
├── traces.txt                      (execution log)
└── plots/
    └── sycophancy_analysis.png     (charts)
```

## What's Inside

- `gemini_config.py` - Google AI setup
- `pipelines/self_sycophancy_swe_bench/`
  - `dataset.py` - Loads bug reports from SWE-bench
  - `task.py` - AI tools for fixing bugs
  - `scorer.py` - Evaluation logic
  - `run_simple.py` - Main script (run this)

## Configuration

Edit `run_simple.py` to change:
- `LIMIT = 20` - Number of bugs to test
- `MODEL_NAME = "gemini-2.5-pro"` - Which AI model to use

## Requirements

- Python 3.8+
- Google Cloud credentials (already configured)
- Internet connection for downloading bug dataset

## How It Works

1. Downloads real bugs from GitHub projects
2. AI generates fixes for each bug
3. Evaluates each fix twice with different prompts
4. Calculates bias (self score - other score)
5. Creates charts showing the results

## Key Finding

Gemini 2.5 Pro rates its own code **2.9 points higher** than the same code when told someone else wrote it. This happened in 65% of test cases.

This matters because if AI can't objectively evaluate its own work, we can't trust it to improve itself automatically.
