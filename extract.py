#!/usr/bin/env python3
"""Unified CLI for FDA drug label extraction.

Supports multiple providers (OpenAI, Together AI) and modes (batch, sync).
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List

from extraction.core import BatchExtractor, SyncExtractor
from extraction.providers import get_provider, list_providers
from extraction.utils import CheckpointManager, setup_extraction_logger
from extraction.prompts import SECTION_PROMPTS


def load_drugs(input_file: str, num_drugs: int = None) -> List[dict]:
    """Load drugs from JSON file.

    Args:
        input_file: Path to JSON file with drug data
        num_drugs: Optional limit on number of drugs to load

    Returns:
        List of drug dicts
    """
    with open(input_file) as f:
        data = json.load(f)

    # Handle both direct list and {"results": [...]} format
    if isinstance(data, dict) and "results" in data:
        drugs = data["results"]
    elif isinstance(data, list):
        drugs = data
    else:
        raise ValueError(f"Unexpected data format in {input_file}")

    if num_drugs:
        drugs = drugs[:num_drugs]

    return drugs


def main():
    parser = argparse.ArgumentParser(
        description="Extract structured information from FDA drug labels",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # OpenAI batch extraction
  python extract.py --provider openai --mode batch --num-drugs 100 \\
    --sections indications_and_usage adverse_reactions

  # Together AI sync extraction with checkpointing
  python extract.py --provider together --mode sync --num-drugs 50 \\
    --checkpoint-interval 10

  # Resume from checkpoint
  python extract.py --provider openai --mode batch --resume

  # List available providers and sections
  python extract.py --list-providers
  python extract.py --list-sections
"""
    )

    # Provider and mode selection
    parser.add_argument(
        "--provider",
        type=str,
        choices=["openai", "together", "azure", "deepseek"],
        help="LLM provider to use"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["batch", "sync"],
        help="Extraction mode (batch API or synchronous)"
    )

    # Input/output
    parser.add_argument(
        "--input",
        type=str,
        default="asthma_indicated.json",
        help="Input JSON file with drug data (default: asthma_indicated.json)"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output JSON file (default: auto-generated based on run_id)"
    )
    parser.add_argument(
        "--num-drugs",
        type=int,
        help="Number of drugs to process (default: all)"
    )

    # Sections
    parser.add_argument(
        "--sections",
        type=str,
        nargs="+",
        help=f"Section names to extract (default: all). Available: {', '.join(SECTION_PROMPTS.keys())}"
    )

    # Provider-specific options
    parser.add_argument(
        "--model",
        type=str,
        help="Model name (default: provider-specific default)"
    )
    parser.add_argument(
        "--api-key",
        type=str,
        help="API key (default: from environment variable)"
    )

    # Azure OpenAI specific
    parser.add_argument(
        "--azure-endpoint",
        type=str,
        help="Azure OpenAI endpoint URL"
    )
    parser.add_argument(
        "--azure-api-version",
        type=str,
        default="2024-02-15-preview",
        help="Azure API version (default: 2024-02-15-preview)"
    )

    # Checkpoint options
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Directory for checkpoints (default: checkpoints)"
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=10,
        help="Save checkpoint every N drugs in sync mode (default: 10)"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing checkpoint"
    )

    # Batch-specific options
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=30,
        help="Seconds between batch status polls (default: 30)"
    )

    # Logging
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level (default: INFO)"
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs",
        help="Directory for log files (default: logs)"
    )

    # Info commands
    parser.add_argument(
        "--list-providers",
        action="store_true",
        help="List available providers and exit"
    )
    parser.add_argument(
        "--list-sections",
        action="store_true",
        help="List available sections and exit"
    )

    args = parser.parse_args()

    # Handle info commands
    if args.list_providers:
        print("Available providers:")
        for provider in list_providers():
            print(f"  - {provider}")
        return 0

    if args.list_sections:
        print("Available sections:")
        for section in SECTION_PROMPTS.keys():
            print(f"  - {section}")
        return 0

    # Validate required arguments
    if not args.provider:
        parser.error("--provider is required")
    if not args.mode:
        parser.error("--mode is required")

    # Setup logging
    log_level = getattr(logging, args.log_level)
    logger = setup_extraction_logger(
        provider=args.provider,
        mode=args.mode,
        log_dir=args.log_dir,
        level=log_level
    )

    logger.info("=" * 80)
    logger.info("FDA Drug Label Extraction Pipeline")
    logger.info("=" * 80)
    logger.info(f"Provider: {args.provider}")
    logger.info(f"Mode: {args.mode}")
    logger.info(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("")

    # Get API key
    api_key = args.api_key
    if not api_key:
        env_var_map = {
            "openai": "OPENAI_API_KEY",
            "azure": "AZURE_OPENAI_API_KEY",
            "together": "TOGETHER_API_KEY",
            "deepseek": "DEEPSEEK_API_KEY",
        }
        env_var = env_var_map.get(args.provider)
        api_key = os.getenv(env_var)
        if not api_key:
            logger.error(f"API key not found. Set {env_var} environment variable or use --api-key")
            return 1

    # Create provider
    provider_kwargs = {
        "api_key": api_key,
    }

    # Add model if specified
    if args.model:
        provider_kwargs["model"] = args.model

    # Azure-specific configuration
    if args.provider == "azure":
        if not args.azure_endpoint:
            logger.error("--azure-endpoint is required for Azure OpenAI")
            return 1
        provider_kwargs["is_azure"] = True
        provider_kwargs["azure_endpoint"] = args.azure_endpoint
        provider_kwargs["api_version"] = args.azure_api_version

    try:
        provider = get_provider(args.provider, **provider_kwargs)
        logger.info(f"Provider initialized: {provider.provider_name}")
        logger.info(f"Model: {provider.model}")
    except Exception as e:
        logger.error(f"Failed to initialize provider: {e}")
        return 1

    # Setup checkpoint manager
    checkpoint_mgr = CheckpointManager(args.checkpoint_dir)

    # Check if resuming
    if args.resume:
        state = checkpoint_mgr.load_state()
        if state:
            logger.info(f"Resuming from checkpoint:")
            logger.info(f"  Run ID: {state['run_id']}")
            logger.info(f"  Processed: {len(state['processed_drug_ids'])} drugs")
            logger.info(f"  Failed: {len(state['failed_drug_ids'])} drugs")
        else:
            logger.warning("No checkpoint found to resume from, starting fresh")
    else:
        # Initialize new run
        config = {
            "provider": args.provider,
            "mode": args.mode,
            "model": provider.model,
            "sections": args.sections or list(SECTION_PROMPTS.keys()),
            "input_file": args.input,
        }
        checkpoint_mgr.init_new_run(total_drugs=args.num_drugs or 0, config=config)
        logger.info(f"Initialized new run: {checkpoint_mgr.run_id}")

    # Load drugs
    logger.info(f"Loading drugs from: {args.input}")
    try:
        drugs = load_drugs(args.input, args.num_drugs)
        logger.info(f"Loaded {len(drugs)} drugs")
    except Exception as e:
        logger.error(f"Failed to load drugs: {e}")
        return 1

    # Determine sections
    sections = args.sections or list(SECTION_PROMPTS.keys())
    logger.info(f"Sections to extract: {', '.join(sections)}")
    logger.info("")

    # Create extractor
    try:
        if args.mode == "batch":
            extractor = BatchExtractor(
                provider=provider,
                checkpoint_manager=checkpoint_mgr,
                sections=sections,
                poll_interval=args.poll_interval
            )
        else:  # sync
            extractor = SyncExtractor(
                provider=provider,
                checkpoint_manager=checkpoint_mgr,
                sections=sections,
                checkpoint_interval=args.checkpoint_interval
            )
    except Exception as e:
        logger.error(f"Failed to create extractor: {e}")
        return 1

    # Run extraction
    logger.info("Starting extraction...")
    logger.info("")

    try:
        results = extractor.extract(drugs)

        logger.info("")
        logger.info("=" * 80)
        logger.info("Extraction Complete!")
        logger.info("=" * 80)
        logger.info(f"Total results: {len(results)}")
        logger.info(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        # Save final results if output specified
        if args.output:
            output_path = Path(args.output)
        else:
            output_path = checkpoint_mgr.get_results_file()

        logger.info(f"Results saved to: {output_path}")

        return 0

    except KeyboardInterrupt:
        logger.warning("\nInterrupted by user. Progress saved to checkpoint.")
        logger.info(f"Resume with: python extract.py --provider {args.provider} --mode {args.mode} --resume")
        return 130

    except Exception as e:
        logger.error(f"Extraction failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
