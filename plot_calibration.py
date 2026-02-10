#!/usr/bin/env python3
"""
Plot calibration curves for LLM confidence vs actual accuracy.
Shows predicted confidence (x-axis) vs actual correctness rate (y-axis).
"""

import json
import matplotlib.pyplot as plt
import numpy as np

# Load results
with open('checkpoints/extraction_results_with_factscore.json') as f:
    data = json.load(f)

results = data.get('results', [])

# Define confidence bins
bins = [0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99, 0.995, 1.0]

# Compute calibration for all entities
predicted_conf = []
actual_accuracy = []
bin_counts = []

for i in range(len(bins)-1):
    low, high = bins[i], bins[i+1]

    # Get entities in this bin
    bin_entities = [
        r for r in results
        if r.get('confidence')
        and low <= r['confidence']['prob_avg'] < high
    ]

    if not bin_entities:
        continue

    # Count correct (factscore >= 3)
    correct = sum(1 for e in bin_entities if e.get('factscore', 0) >= 3)
    total = len(bin_entities)
    accuracy = correct / total

    # Use midpoint of bin as predicted confidence
    midpoint = (low + high) / 2

    predicted_conf.append(midpoint)
    actual_accuracy.append(accuracy)
    bin_counts.append(total)

# Also compute per-section calibration
sections = ['indications_and_usage', 'adverse_reactions', 'drug_interactions', 'contraindications']
section_colors = {
    'indications_and_usage': '#2E86AB',
    'adverse_reactions': '#A23B72',
    'drug_interactions': '#F18F01',
    'contraindications': '#C73E1D'
}

section_calibrations = {}

for section in sections:
    section_results = [r for r in results if r.get('section') == section]

    if not section_results:
        continue

    sec_pred = []
    sec_acc = []

    for i in range(len(bins)-1):
        low, high = bins[i], bins[i+1]

        bin_entities = [
            r for r in section_results
            if r.get('confidence')
            and low <= r['confidence']['prob_avg'] < high
        ]

        if len(bin_entities) < 2:  # Skip bins with too few samples
            continue

        correct = sum(1 for e in bin_entities if e.get('factscore', 0) >= 3)
        total = len(bin_entities)
        accuracy = correct / total
        midpoint = (low + high) / 2

        sec_pred.append(midpoint)
        sec_acc.append(accuracy)

    if sec_pred:
        section_calibrations[section] = (sec_pred, sec_acc)

# Create figure with 2 subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# ========================================
# Plot 1: Overall Calibration
# ========================================
ax1.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect Calibration', alpha=0.3)
ax1.plot(predicted_conf, actual_accuracy, 'o-', linewidth=2, markersize=8,
         color='#2E86AB', label='Model')

# Add point sizes based on bin counts
for x, y, count in zip(predicted_conf, actual_accuracy, bin_counts):
    ax1.scatter(x, y, s=count*2, alpha=0.3, color='#2E86AB')

ax1.set_xlabel('Predicted Confidence (prob_avg)', fontsize=12)
ax1.set_ylabel('Actual Accuracy (factscore ≥ 3)', fontsize=12)
ax1.set_title('Calibration Curve: All Sections', fontsize=14, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, 1.05)
ax1.set_ylim(0, 1.05)
ax1.set_aspect('equal')

# Add text annotation
total_entities = len([r for r in results if r.get('confidence')])
overall_accuracy = sum(1 for r in results if r.get('factscore', 0) >= 3) / total_entities
ax1.text(0.05, 0.95, f'n = {total_entities}\nAccuracy = {overall_accuracy:.1%}',
         fontsize=10, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# ========================================
# Plot 2: Section-Specific Calibration
# ========================================
ax2.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect', alpha=0.3)

section_labels = {
    'indications_and_usage': 'Indications',
    'adverse_reactions': 'Adverse Reactions',
    'drug_interactions': 'Drug Interactions',
    'contraindications': 'Contraindications'
}

for section, (pred, acc) in section_calibrations.items():
    color = section_colors[section]
    label = section_labels[section]
    ax2.plot(pred, acc, 'o-', linewidth=2, markersize=6, color=color, label=label)

ax2.set_xlabel('Predicted Confidence (prob_avg)', fontsize=12)
ax2.set_ylabel('Actual Accuracy (factscore ≥ 3)', fontsize=12)
ax2.set_title('Calibration Curves by Section', fontsize=14, fontweight='bold')
ax2.legend(fontsize=9, loc='lower right')
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 1.05)
ax2.set_ylim(0, 1.05)
ax2.set_aspect('equal')

plt.tight_layout()
plt.savefig('calibration_curves.png', dpi=300, bbox_inches='tight')
print('✓ Saved calibration plot to: calibration_curves.png')
plt.close()

# ========================================
# Plot 3: Expected Calibration Error (ECE)
# ========================================
fig, ax = plt.subplots(figsize=(10, 6))

# Compute ECE per section
section_ece = {}
for section in sections:
    section_results = [r for r in results if r.get('section') == section]

    if not section_results:
        continue

    total_error = 0
    total_count = 0

    for i in range(len(bins)-1):
        low, high = bins[i], bins[i+1]

        bin_entities = [
            r for r in section_results
            if r.get('confidence')
            and low <= r['confidence']['prob_avg'] < high
        ]

        if not bin_entities:
            continue

        correct = sum(1 for e in bin_entities if e.get('factscore', 0) >= 3)
        total = len(bin_entities)
        accuracy = correct / total
        midpoint = (low + high) / 2

        error = abs(accuracy - midpoint)
        total_error += error * total
        total_count += total

    if total_count > 0:
        ece = total_error / total_count
        section_ece[section] = ece

# Bar plot
section_names = [section_labels[s] for s in section_ece.keys()]
ece_values = list(section_ece.values())
colors = [section_colors[s] for s in section_ece.keys()]

bars = ax.bar(section_names, ece_values, color=colors, alpha=0.7, edgecolor='black')

# Add value labels on bars
for bar, val in zip(bars, ece_values):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_ylabel('Expected Calibration Error (ECE)', fontsize=12)
ax.set_title('Calibration Error by Section', fontsize=14, fontweight='bold')
ax.set_ylim(0, max(ece_values) * 1.2 if ece_values else 0.1)
ax.grid(True, axis='y', alpha=0.3)
plt.xticks(rotation=15, ha='right')

plt.tight_layout()
plt.savefig('calibration_error_by_section.png', dpi=300, bbox_inches='tight')
print('✓ Saved ECE plot to: calibration_error_by_section.png')
plt.close()

# Print summary
print('\nCalibration Summary:')
print('=' * 60)
for section, ece in section_ece.items():
    print(f'{section_labels[section]:25s}: ECE = {ece:.4f}')
print()
print('Lower ECE = better calibration (0 = perfect)')
