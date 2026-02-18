# Scripts Directory

Utility and analysis scripts for the extraction pipeline.

## Directory Structure

```
scripts/
├── analysis/                    # Analysis & visualization scripts
│   ├── plot_calibration.py      # Generate calibration curves
│   └── plot_calibration_grid.py # Grid-based calibration plots
│
├── utils/                       # Utility scripts
│   ├── process_together_results.py  # Process Together AI results
│   └── test_together_logprobs.py    # Test Together AI logprobs
│
├── run_pipeline.py              # Legacy pipeline runner
└── README.md                    # This file
```

## Usage

### Analysis Scripts

**Calibration Plots:**
```bash
python scripts/analysis/plot_calibration.py results/extractions/extraction_results_*.json
python scripts/analysis/plot_calibration_grid.py results/extractions/extraction_results_*.json
```

Output: Saved to `results/plots/`

### Utility Scripts

**Process Together AI Results:**
```bash
python scripts/utils/process_together_results.py checkpoints/together_batch_*.jsonl
```

**Test Together AI Logprobs:**
```bash
python scripts/utils/test_together_logprobs.py
```

## Note

These are supplementary scripts for analysis and testing. For main extraction, use:
```bash
python extract.py --provider openai --mode batch --num-drugs 100
```

See [EXTRACTION_USAGE.md](../EXTRACTION_USAGE.md) for complete documentation.
