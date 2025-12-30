# Genomic Variant Effect Prediction

An ML model to predict pathogenicity and functional effects of genetic variants using ClinVar annotations and pre-computed functional scores.

## Overview

This project builds a machine learning classifier to predict whether genetic variants are pathogenic (disease-causing) or benign. The model uses curated labels from ClinVar and leverages pre-computed functional annotations from dbNSFP, avoiding expensive feature recalculation.

## Features

- ClinVar data parsing and quality filtering (expert-reviewed variants)
- Integration with dbNSFP pre-computed scores (SIFT, PolyPhen, CADD, etc.)
- gnomAD population frequency filtering
- Ensemble classifier with calibrated probability outputs
- SHAP-based feature importance analysis
- VCF annotation pipeline for new variants

## Project Structure

```
genomic-variant-prediction/
├── src/
│   ├── data/           # Data loaders and VCF parsing
│   ├── features/       # Feature extraction and engineering
│   ├── models/         # ML model implementations
│   └── evaluation/     # Metrics and interpretation
├── tests/              # Unit and integration tests
├── notebooks/          # Exploratory analysis notebooks
├── docs/               # Documentation and implementation plans
└── data/
    ├── raw/            # Downloaded VCF/TSV files
    ├── processed/      # Merged feature matrices
    └── external/       # Reference data
```

## Data Sources

| Dataset | Description | Access |
|---------|-------------|--------|
| ClinVar | Pathogenic/benign variant classifications | [NCBI ClinVar](https://ncbi.nlm.nih.gov/clinvar) |
| gnomAD | Population allele frequencies | [gnomAD](https://gnomad.broadinstitute.org) |
| dbNSFP | Pre-computed functional predictions | [dbNSFP](https://sites.google.com/site/jpopgen/dbNSFP) |
| COSMIC | Somatic cancer mutations | [COSMIC](https://cancer.sanger.ac.uk/cosmic) |

## Requirements

- Python 3.9+
- cyvcf2 (VCF parsing)
- pandas, numpy (data handling)
- scikit-learn (ML algorithms)
- imbalanced-learn (class balancing)
- shap (model interpretation)

## Installation

```bash
git clone https://github.com/Sakeeb91/genomic-variant-prediction.git
cd genomic-variant-prediction
pip install -r requirements.txt
```

## Quick Start

```python
from src.data.clinvar import ClinVarLoader
from src.models.classifier import VariantClassifier

# Load high-confidence ClinVar variants
loader = ClinVarLoader()
variants = loader.load(review_status="expert_panel")

# Train classifier
clf = VariantClassifier()
clf.fit(variants.features, variants.labels)

# Predict on new variants
predictions = clf.predict_proba(new_variants)
```

## License

MIT License

## Contributing

Contributions welcome. Please read the implementation plan in `docs/IMPLEMENTATION_PLAN.md` before starting.
