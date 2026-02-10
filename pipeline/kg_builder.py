"""End-to-end knowledge graph builder pipeline."""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from tqdm import tqdm

from extraction.llm_extractor import LLMExtractor
from extraction.schemas import ExtractionResult, DrugKnowledgeGraph
from grounding.grounding_pipeline import GroundingPipeline


class KGBuilder:
    """Build knowledge graphs from FDA drug labels."""

    def __init__(self, config: dict):
        """
        Initialize the KG builder.

        Args:
            config: Configuration dict
        """
        self.config = config
        self.extractor = LLMExtractor(config)
        self.grounder = GroundingPipeline(config)

        # Output settings
        extraction_config = config.get("extraction", {})
        self.output_dir = Path(extraction_config.get("output_dir", "./extractions"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.save_intermediate = extraction_config.get("save_intermediate", True)

    def process_drug_label(
        self,
        drug_label: dict,
        sections: Optional[list[str]] = None,
    ) -> DrugKnowledgeGraph:
        """
        Process a single drug label through extraction and grounding.

        Args:
            drug_label: The drug label dict from FDA data
            sections: Optional list of sections to process

        Returns:
            DrugKnowledgeGraph with grounded extractions
        """
        # Get drug identifiers
        drug_label_id = drug_label.get("id", drug_label.get("set_id", "unknown"))
        openfda = drug_label.get("openfda", {})

        # Extract from all sections
        extraction_results = self.extractor.extract_all_sections(drug_label, sections)

        # Ground all extractions
        grounded_results = self.grounder.ground_all_results(extraction_results)

        # Build knowledge graph
        kg = DrugKnowledgeGraph(
            drug_label_id=drug_label_id,
            drug_name=(openfda.get("brand_name", ["Unknown"]) or ["Unknown"])[0],
            brand_names=openfda.get("brand_name"),
            generic_names=openfda.get("generic_name"),
            rxcui=openfda.get("rxcui"),
            unii=openfda.get("unii"),
            manufacturer=(openfda.get("manufacturer_name", [None]) or [None])[0],
            extractions={
                section: result.extractions
                for section, result in grounded_results.items()
            },
            extraction_timestamp=datetime.utcnow(),
            grounding_timestamp=datetime.utcnow(),
        )

        # Save intermediate result if enabled
        if self.save_intermediate:
            self._save_intermediate(kg)

        return kg

    def process_batch(
        self,
        drug_labels: list[dict],
        sections: Optional[list[str]] = None,
        progress: bool = True,
    ) -> list[DrugKnowledgeGraph]:
        """
        Process a batch of drug labels.

        Args:
            drug_labels: List of drug label dicts
            sections: Optional list of sections to process
            progress: Whether to show progress bar

        Returns:
            List of DrugKnowledgeGraph objects
        """
        results = []
        iterator = tqdm(drug_labels, desc="Processing drug labels") if progress else drug_labels

        for drug_label in iterator:
            try:
                kg = self.process_drug_label(drug_label, sections)
                results.append(kg)
            except Exception as e:
                drug_id = drug_label.get("id", drug_label.get("set_id", "unknown"))
                print(f"Error processing {drug_id}: {e}")
                continue

        return results

    def process_file(
        self,
        input_file: str,
        output_file: Optional[str] = None,
        sections: Optional[list[str]] = None,
        limit: Optional[int] = None,
    ) -> list[DrugKnowledgeGraph]:
        """
        Process drug labels from a JSON file.

        Args:
            input_file: Path to input JSON file
            output_file: Optional path to save output
            sections: Optional list of sections to process
            limit: Optional limit on number of drugs to process

        Returns:
            List of DrugKnowledgeGraph objects
        """
        # Load input data
        with open(input_file, 'r') as f:
            data = json.load(f)

        drug_labels = data.get("results", [])

        if limit:
            drug_labels = drug_labels[:limit]

        print(f"Processing {len(drug_labels)} drug labels...")

        # Process
        results = self.process_batch(drug_labels, sections)

        # Get grounding stats
        all_grounded_results = {}
        for kg in results:
            for section, extractions in kg.extractions.items():
                if section not in all_grounded_results:
                    all_grounded_results[section] = ExtractionResult(
                        drug_label_id="aggregate",
                        drug_name="aggregate",
                        section=section,
                        section_text="",
                        extractions=[],
                        extraction_model="",
                    )
                all_grounded_results[section].extractions.extend(extractions)

        stats = self.grounder.get_grounding_stats(all_grounded_results)
        self._print_stats(stats)

        # Save output
        if output_file:
            self._save_output(results, output_file)

        return results

    def _save_intermediate(self, kg: DrugKnowledgeGraph) -> None:
        """Save intermediate result for a single drug."""
        safe_name = kg.drug_label_id.replace("/", "_").replace("\\", "_")
        output_path = self.output_dir / f"{safe_name}.json"

        with open(output_path, 'w') as f:
            json.dump(kg.model_dump(mode="json"), f, indent=2, default=str)

    def _save_output(self, results: list[DrugKnowledgeGraph], output_file: str) -> None:
        """Save all results to output file."""
        output_data = {
            "meta": {
                "total_drugs": len(results),
                "extraction_timestamp": datetime.utcnow().isoformat(),
                "config": {
                    "llm_provider": self.config["llm"]["provider"],
                    "llm_model": (
                        self.config["llm"]["azure"]["deployment"]
                        if self.config["llm"]["provider"] == "azure"
                        else self.config["llm"]["openai"]["model"]
                    ),
                }
            },
            "results": [kg.model_dump(mode="json") for kg in results]
        }

        with open(output_file, 'w') as f:
            json.dump(output_data, f, indent=2, default=str)

        print(f"Results saved to {output_file}")

    def _print_stats(self, stats: dict) -> None:
        """Print grounding statistics."""
        print("\n" + "="*50)
        print("GROUNDING STATISTICS")
        print("="*50)
        print(f"Total extractions: {stats['total_extractions']}")
        print(f"Grounded: {stats['grounded']} ({stats['grounding_rate']*100:.1f}%)")
        print(f"Ungrounded: {stats['ungrounded']}")

        if stats['by_match_type']:
            print("\nBy match type:")
            for match_type, count in stats['by_match_type'].items():
                print(f"  {match_type}: {count}")

        if stats['by_ontology']:
            print("\nBy ontology:")
            for ontology, count in stats['by_ontology'].items():
                print(f"  {ontology}: {count}")

        if stats['by_section']:
            print("\nBy section:")
            for section, section_stats in stats['by_section'].items():
                rate = section_stats['grounded'] / section_stats['total'] * 100 if section_stats['total'] > 0 else 0
                print(f"  {section}: {section_stats['grounded']}/{section_stats['total']} ({rate:.1f}%)")

        print("="*50 + "\n")

    def close(self):
        """Clean up resources."""
        self.grounder.close()
