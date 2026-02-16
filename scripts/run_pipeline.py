#!/usr/bin/env python3
"""CLI entry point for FDA drug label KG pipeline."""

import argparse
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from pipeline.kg_builder import KGBuilder


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Extract and ground knowledge from FDA drug labels"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--input",
        type=str,
        help="Path to input JSON file (overrides config)"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Path to output JSON file (overrides config)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit number of drugs to process"
    )
    parser.add_argument(
        "--sections",
        type=str,
        nargs="+",
        help="Sections to process (overrides config)"
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["openai", "azure"],
        help="LLM provider to use (overrides config)"
    )
    parser.add_argument(
        "--no-grounding",
        action="store_true",
        help="Skip grounding step (extraction only)"
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Verbose output"
    )

    args = parser.parse_args()

    # Load environment variables
    load_dotenv()

    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)

    config = load_config(args.config)

    # Override config with CLI args
    if args.provider:
        config["llm"]["provider"] = args.provider

    if args.sections:
        config["extraction"]["sections"] = args.sections

    input_file = args.input or config.get("data", {}).get("input_file", "asthma_indicated.json")
    output_file = args.output or config.get("data", {}).get("output_file", "knowledge_graph.json")

    # Validate input file
    if not Path(input_file).exists():
        print(f"Error: Input file not found: {input_file}")
        sys.exit(1)

    if args.verbose:
        print(f"Config: {args.config}")
        print(f"Input: {input_file}")
        print(f"Output: {output_file}")
        print(f"Provider: {config['llm']['provider']}")
        print(f"Sections: {config['extraction']['sections']}")
        if args.limit:
            print(f"Limit: {args.limit}")

    # Build KG
    try:
        builder = KGBuilder(config)
        results = builder.process_file(
            input_file=input_file,
            output_file=output_file,
            sections=args.sections,
            limit=args.limit,
        )

        print(f"\nProcessed {len(results)} drug labels successfully!")

    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)
    finally:
        if 'builder' in dir():
            builder.close()


if __name__ == "__main__":
    main()
