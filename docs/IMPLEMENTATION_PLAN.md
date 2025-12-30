# Genomic Variant Effect Prediction - Implementation Plan

## Expert Role

**Role:** Bioinformatics ML Engineer

**Rationale:** This project requires expertise in both genomics data formats and machine learning:
- Understanding VCF format and variant annotation
- Knowledge of ClinVar classification criteria and confidence levels
- Familiarity with functional prediction scores (SIFT, PolyPhen, CADD)
- Experience with class imbalance handling in biomedical ML
- Awareness of clinical significance thresholds

A pure ML engineer would miss domain nuances (e.g., VUS filtering, population stratification). A pure bioinformatician might under-engineer the ML pipeline and miss calibration issues.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       GENOMIC VARIANT EFFECT PREDICTION                      │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   DATA SOURCES  │     │   PROCESSING    │     │    MODELING     │
│                 │     │                 │     │                 │
│ ┌─────────────┐ │     │ ┌─────────────┐ │     │ ┌─────────────┐ │
│ │   ClinVar   │─┼────>│ │ VCF Parser  │ │     │ │  Feature    │ │
│ │   (VCF)     │ │     │ │  (cyvcf2)   │─┼────>│ │  Merger     │ │
│ └─────────────┘ │     │ └─────────────┘ │     │ └─────────────┘ │
│                 │     │        │        │     │        │        │
│ ┌─────────────┐ │     │        v        │     │        v        │
│ │   dbNSFP    │─┼────>│ ┌─────────────┐ │     │ ┌─────────────┐ │
│ │   (TSV)     │ │     │ │  Annotator  │ │     │ │ Classifier  │ │
│ └─────────────┘ │     │ │ - Scores    │ │     │ │ - RF/XGB    │ │
│                 │     │ │ - Freq      │ │     │ │ - Ensemble  │ │
│ ┌─────────────┐ │     │ └─────────────┘ │     │ └─────────────┘ │
│ │   gnomAD    │─┼────>│        │        │     │        │        │
│ │   (API)     │ │     │        v        │     │        v        │
│ └─────────────┘ │     │ ┌─────────────┐ │     │ ┌─────────────┐ │
│                 │     │ │  Feature    │ │     │ │ Calibrator  │ │
│ ┌─────────────┐ │     │ │  Store      │─┼────>│ │ (Platt)     │ │
│ │   COSMIC    │─┼────>│ │  (Parquet)  │ │     │ └─────────────┘ │
│ │  (Optional) │ │     │ └─────────────┘ │     │                 │
└─────────────────┘     └─────────────────┘     └─────────────────┘
                                                        │
                                                        v
                               ┌─────────────────────────────────────┐
                               │           EVALUATION                │
                               │                                     │
                               │  ┌───────────┐     ┌───────────┐   │
                               │  │  Metrics  │     │   SHAP    │   │
                               │  │ (PR-AUC)  │     │ Analysis  │   │
                               │  └───────────┘     └───────────┘   │
                               │                                     │
                               │  ┌───────────┐     ┌───────────┐   │
                               │  │ Calibration│    │  Variant  │   │
                               │  │ Curve     │     │ Annotator │   │
                               │  └───────────┘     └───────────┘   │
                               └─────────────────────────────────────┘
```

### Data Flow

1. **Ingestion:** Download ClinVar VCF, dbNSFP scores, gnomAD frequencies
2. **Parsing:** Extract variant identifiers (chr-pos-ref-alt) and labels
3. **Annotation:** Merge ClinVar with dbNSFP scores
4. **Filtering:** Remove VUS, apply gnomAD frequency thresholds
5. **Modeling:** Train ensemble classifier with class balancing
6. **Calibration:** Calibrate probabilities with Platt scaling
7. **Evaluation:** Compute PR-AUC, feature importance, calibration curves

---

## Technology Selection

| Component | Choice | Rationale | Alternative | Tradeoff |
|-----------|--------|-----------|-------------|----------|
| VCF Parsing | cyvcf2 | Fast C-based parser | pyvcf | 10x slower |
| Feature DB | dbNSFP | Pre-computed, comprehensive | VEP | Requires annotation |
| ML Framework | scikit-learn | Simple, reliable | XGBoost | May need XGB later |
| Imbalance | imbalanced-learn | SMOTE, undersampling | Class weights | More options |
| Interpretation | SHAP | Model-agnostic | LIME | Better for trees |
| Storage | Parquet | Columnar, compressed | SQLite | Less analysis-friendly |

### Key Libraries

```
cyvcf2>=0.30           # Fast VCF parsing
pandas>=2.0            # Data manipulation
numpy>=1.24            # Numerical operations
scikit-learn>=1.3      # ML algorithms
imbalanced-learn>=0.11 # Class balancing
shap>=0.42             # Model interpretation
pyarrow>=14.0          # Parquet I/O
requests>=2.31         # HTTP for gnomAD API
pytest>=7.4            # Testing
matplotlib>=3.7        # Visualization
seaborn>=0.12          # Statistical plots
```

---

## Phased Implementation Plan

### Phase 1: Data Infrastructure (Foundation)

**Objective:** Establish reliable data access and parsing for ClinVar and dbNSFP

**Scope:**
- `src/data/clinvar.py` - ClinVarLoader class
- `src/data/dbnsfp.py` - DbNSFPLoader class
- `src/data/vcf_utils.py` - VCF parsing utilities
- `tests/test_data.py` - Unit tests

**Deliverables:**
1. ClinVar VCF downloader and parser
2. Quality filtering by review status
3. dbNSFP score extraction
4. Variant key normalization (chr-pos-ref-alt)
5. Test suite with sample variants

**Technical Challenges:**
- ClinVar VCF is ~1GB; use streaming parser
- dbNSFP is ~30GB; need efficient lookup strategy
- VCF format variations; normalize carefully

**Verification:**
```bash
# Download ClinVar
python -m src.data.clinvar --download --output data/raw/clinvar.vcf.gz

# Parse and filter
python -c "
from src.data.clinvar import ClinVarLoader
loader = ClinVarLoader()
df = loader.load(review_status='expert_panel')
print(f'Loaded {len(df)} high-confidence variants')
"
```

**Definition of Done:**
- [ ] ClinVar VCF downloads and parses without errors
- [ ] Filter to expert-reviewed variants reduces to ~50k variants
- [ ] Variant keys match between ClinVar and dbNSFP
- [ ] All tests pass with `pytest tests/test_data.py`

**Code Skeleton:**

```python
# src/data/clinvar.py
"""ClinVar variant data loader and parser."""

from cyvcf2 import VCF
from pathlib import Path
import pandas as pd
from typing import Optional, List
import logging

logger = logging.getLogger(__name__)

# ClinVar clinical significance mapping
SIGNIFICANCE_MAP = {
    "Pathogenic": 1,
    "Likely_pathogenic": 1,
    "Benign": 0,
    "Likely_benign": 0,
    "Uncertain_significance": -1,  # VUS - filter out
}

# Review status confidence levels
REVIEW_LEVELS = {
    "practice_guideline": 4,
    "reviewed_by_expert_panel": 3,
    "criteria_provided,_multiple_submitters,_no_conflicts": 2,
    "criteria_provided,_single_submitter": 1,
    "no_assertion_criteria_provided": 0,
}


class ClinVarLoader:
    """Load and parse ClinVar variant classifications.

    Attributes:
        vcf_path: Path to ClinVar VCF file
    """

    DOWNLOAD_URL = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz"

    def __init__(self, vcf_path: str = "data/raw/clinvar.vcf.gz"):
        self.vcf_path = Path(vcf_path)

    def download(self) -> None:
        """Download latest ClinVar VCF from NCBI FTP."""
        # TODO: Implement download with progress
        raise NotImplementedError

    def load(
        self,
        review_status: str = "expert_panel",
        significance: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Load ClinVar variants filtered by review status.

        Args:
            review_status: Minimum review status (expert_panel, multiple_submitters, etc.)
            significance: List of clinical significance terms to include

        Returns:
            DataFrame with columns: variant_key, chrom, pos, ref, alt,
            significance, review_status, gene
        """
        # TODO: Implement VCF parsing and filtering
        raise NotImplementedError

    def _parse_info(self, info: dict) -> dict:
        """Extract relevant INFO fields from VCF record."""
        # TODO: Extract CLNSIG, CLNREVSTAT, GENEINFO
        raise NotImplementedError

    @staticmethod
    def make_variant_key(chrom: str, pos: int, ref: str, alt: str) -> str:
        """Create normalized variant identifier."""
        return f"{chrom}-{pos}-{ref}-{alt}"
```

---

### Phase 2: Feature Engineering (Score Integration)

**Objective:** Merge ClinVar variants with dbNSFP pre-computed scores

**Scope:**
- `src/features/dbnsfp_merger.py` - Score merger
- `src/features/feature_selector.py` - Feature selection
- `src/features/missing_handler.py` - Missing value imputation
- `tests/test_features.py` - Feature tests

**Deliverables:**
1. dbNSFP lookup by variant key
2. Score extraction (SIFT, PolyPhen, CADD, REVEL, etc.)
3. Missing value handling strategy
4. Feature correlation analysis
5. Feature caching to Parquet

**Technical Challenges:**
- dbNSFP is huge; use tabix for indexed lookup
- Many missing values; need imputation strategy
- Score ranges vary; may need normalization

**Verification:**
```bash
# Merge features
python -m src.features.dbnsfp_merger --clinvar data/processed/clinvar_filtered.parquet

# Check coverage
python -c "
import pandas as pd
df = pd.read_parquet('data/processed/features.parquet')
print(df.isnull().mean())
"
```

**Definition of Done:**
- [ ] dbNSFP scores merge with >90% of ClinVar variants
- [ ] At least 10 functional prediction scores available
- [ ] Missing values handled consistently
- [ ] All tests pass with `pytest tests/test_features.py`

**Code Skeleton:**

```python
# src/features/dbnsfp_merger.py
"""Merge ClinVar variants with dbNSFP functional scores."""

import pandas as pd
from pathlib import Path
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)

# Key dbNSFP scores to extract
SCORE_COLUMNS = [
    "SIFT_score",
    "SIFT_pred",
    "Polyphen2_HDIV_score",
    "Polyphen2_HVAR_score",
    "CADD_phred",
    "REVEL_score",
    "MetaLR_score",
    "MutationTaster_pred",
    "FATHMM_score",
    "GERP++_RS",
    "phyloP100way_vertebrate",
    "phastCons100way_vertebrate",
]


class DbNSFPMerger:
    """Merge ClinVar variants with dbNSFP scores.

    Attributes:
        dbnsfp_path: Path to dbNSFP database (tabix-indexed)
    """

    def __init__(self, dbnsfp_path: str):
        self.dbnsfp_path = Path(dbnsfp_path)

    def merge(
        self,
        variants: pd.DataFrame,
        scores: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Merge variants with dbNSFP scores.

        Args:
            variants: DataFrame with variant_key, chrom, pos columns
            scores: List of score columns to extract (default: SCORE_COLUMNS)

        Returns:
            DataFrame with original columns plus score columns
        """
        # TODO: Implement tabix-based lookup
        raise NotImplementedError

    def _lookup_variant(self, chrom: str, pos: int) -> Optional[dict]:
        """Look up single variant in dbNSFP."""
        # TODO: Use pysam.TabixFile for lookup
        raise NotImplementedError
```

---

### Phase 3: Model Development (Classification)

**Objective:** Build and train variant pathogenicity classifier

**Scope:**
- `src/models/classifier.py` - VariantClassifier class
- `src/models/balancing.py` - Class imbalance handling
- `src/models/calibration.py` - Probability calibration
- `tests/test_models.py` - Model tests

**Deliverables:**
1. Random Forest baseline classifier
2. SMOTE oversampling for minority class
3. Platt scaling for probability calibration
4. Cross-validation with stratified splits
5. Model persistence with joblib

**Technical Challenges:**
- Severe class imbalance (10:1 or worse)
- Need calibrated probabilities for clinical use
- Avoid data leakage with proper CV

**Verification:**
```bash
# Train classifier
python -m src.models.classifier --train --cv 5

# Evaluate
python -c "
from src.models.classifier import VariantClassifier
clf = VariantClassifier.load('models/variant_classifier.joblib')
print(f'ROC-AUC: {clf.roc_auc_:.3f}')
"
```

**Definition of Done:**
- [ ] Classifier achieves >0.85 ROC-AUC on held-out data
- [ ] PR-AUC exceeds 0.70 (important for imbalanced data)
- [ ] Calibrated probabilities match observed frequencies
- [ ] All tests pass with `pytest tests/test_models.py`

**Code Skeleton:**

```python
# src/models/classifier.py
"""Variant pathogenicity classifier."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
from imblearn.over_sampling import SMOTE
import joblib
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class VariantClassifier:
    """Classify variants as pathogenic or benign.

    Uses Random Forest with SMOTE oversampling and Platt calibration.

    Attributes:
        model: Calibrated classifier
        feature_names: List of feature column names
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 15,
        random_state: int = 42
    ):
        self.base_model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1
        )
        self.model = None
        self.feature_names = None
        self.roc_auc_ = None
        self.pr_auc_ = None

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        apply_smote: bool = True
    ) -> "VariantClassifier":
        """Train classifier with optional SMOTE oversampling.

        Args:
            X: Feature matrix
            y: Binary labels (0=benign, 1=pathogenic)
            apply_smote: Whether to apply SMOTE oversampling

        Returns:
            Self for method chaining
        """
        self.feature_names = list(X.columns)

        # Apply SMOTE if requested
        if apply_smote:
            smote = SMOTE(random_state=42)
            X_resampled, y_resampled = smote.fit_resample(X, y)
        else:
            X_resampled, y_resampled = X, y

        # Train with calibration
        self.model = CalibratedClassifierCV(
            self.base_model,
            method="sigmoid",  # Platt scaling
            cv=5
        )
        self.model.fit(X_resampled, y_resampled)

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict pathogenicity probabilities.

        Args:
            X: Feature matrix

        Returns:
            Array of probabilities (n_samples, 2)
        """
        return self.model.predict_proba(X)

    def save(self, path: str) -> None:
        """Save trained model to disk."""
        joblib.dump({
            "model": self.model,
            "feature_names": self.feature_names,
            "roc_auc": self.roc_auc_,
            "pr_auc": self.pr_auc_
        }, path)

    @classmethod
    def load(cls, path: str) -> "VariantClassifier":
        """Load trained model from disk."""
        data = joblib.load(path)
        instance = cls()
        instance.model = data["model"]
        instance.feature_names = data["feature_names"]
        instance.roc_auc_ = data.get("roc_auc")
        instance.pr_auc_ = data.get("pr_auc")
        return instance
```

---

### Phase 4: Model Evaluation (Interpretation)

**Objective:** Evaluate model performance and interpret predictions

**Scope:**
- `src/evaluation/metrics.py` - PR-AUC, calibration metrics
- `src/evaluation/shap_analysis.py` - SHAP feature importance
- `src/evaluation/calibration.py` - Calibration curves
- `tests/test_evaluation.py` - Evaluation tests

**Deliverables:**
1. PR-AUC and ROC-AUC computation
2. Calibration curve plotting
3. SHAP summary and dependence plots
4. Feature importance ranking
5. Error analysis on misclassified variants

**Technical Challenges:**
- SHAP computation slow for large datasets; subsample
- PR-AUC more important than ROC-AUC for imbalanced data
- Need to explain predictions for clinical trust

**Verification:**
```bash
# Generate evaluation report
python -m src.evaluation.metrics --model models/variant_classifier.joblib

# SHAP analysis
python -m src.evaluation.shap_analysis --output reports/shap/
```

**Definition of Done:**
- [ ] PR-AUC computed and exceeds 0.70
- [ ] Calibration curve shows good calibration
- [ ] SHAP identifies top contributing features
- [ ] All tests pass with `pytest tests/test_evaluation.py`

**Code Skeleton:**

```python
# src/evaluation/metrics.py
"""Evaluation metrics for variant classification."""

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    calibration_curve
)
import matplotlib.pyplot as plt
from typing import Tuple, Dict


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray
) -> Dict[str, float]:
    """Compute comprehensive classification metrics.

    Args:
        y_true: True binary labels
        y_prob: Predicted probabilities for positive class

    Returns:
        Dictionary of metric names and values
    """
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "prevalence": y_true.mean(),
    }


def plot_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    output_path: str = None
) -> plt.Figure:
    """Plot calibration curve (reliability diagram).

    Args:
        y_true: True binary labels
        y_prob: Predicted probabilities
        n_bins: Number of calibration bins
        output_path: Optional path to save figure

    Returns:
        matplotlib Figure
    """
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)

    fig, ax = plt.subplots(figsize=(8, 8))

    # Perfect calibration line
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")

    # Model calibration
    ax.plot(prob_pred, prob_true, "o-", label="Model")

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration Curve")
    ax.legend()
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig
```

---

### Phase 5: Variant Annotator (Application)

**Objective:** Build pipeline to annotate new variants with predictions

**Scope:**
- `src/annotator/pipeline.py` - VCF annotation pipeline
- `src/annotator/report.py` - Report generation
- `notebooks/annotation_demo.ipynb` - Demo notebook

**Deliverables:**
1. VCF input parsing for new variants
2. Feature extraction from dbNSFP
3. Prediction with confidence intervals
4. HTML/JSON report generation
5. Demo notebook

**Technical Challenges:**
- Handle variants not in dbNSFP
- Provide uncertainty estimates
- Format for clinical interpretation

**Verification:**
```bash
# Annotate test VCF
python -m src.annotator.pipeline --input test_variants.vcf --output annotated.json

# Generate report
python -m src.annotator.report --input annotated.json --output report.html
```

**Definition of Done:**
- [ ] Pipeline annotates VCF in <1 minute for 1000 variants
- [ ] Missing features handled gracefully
- [ ] Report includes prediction, confidence, top features
- [ ] Demo notebook runs end-to-end

---

## Risk Assessment

| Risk | Likelihood | Impact | L x I | Early Warning | Mitigation |
|------|------------|--------|-------|---------------|------------|
| dbNSFP too large for laptop | High | High | 9 | Disk space warnings | Use cloud VM or subset by chromosome |
| Class imbalance degrades model | High | Medium | 6 | Low PR-AUC | SMOTE, class weights, PR-AUC focus |
| ClinVar label noise | Medium | High | 6 | Expert vs non-expert disagreement | Filter to expert-reviewed only |
| VCF format variations | Medium | Medium | 4 | Parsing errors | Robust parser with fallbacks |
| Missing dbNSFP scores | Medium | Medium | 4 | High null rate | Imputation, flag missing |
| cyvcf2 installation fails | Low | Medium | 2 | Import errors | Use pyvcf as fallback |

### Contingency Plans

**If dbNSFP is too large:**
- Download per-chromosome files (smaller)
- Use web API for lookup instead of local file
- Focus on subset of scores (CADD, REVEL only)

**If class imbalance severe:**
- Use ensemble of balanced subsets
- Focus entirely on PR-AUC optimization
- Consider cost-sensitive learning

---

## Testing Strategy

### Test Pyramid

```
                    ┌─────────┐
                    │ System  │  <- End-to-end annotation test
                   ┌┴─────────┴┐
                   │Integration│  <- Data merge + model tests
                  ┌┴───────────┴┐
                  │    Unit     │  <- Individual function tests
                  └─────────────┘
```

### Framework

- **pytest** for all testing
- **pytest-cov** for coverage
- **hypothesis** for property-based testing (VCF parsing)

### First Three Tests

```python
# tests/test_data.py

import pytest
import pandas as pd
from src.data.clinvar import ClinVarLoader


class TestClinVarLoader:
    """Test ClinVar data loading."""

    def test_make_variant_key(self):
        """Variant key format is correct."""
        key = ClinVarLoader.make_variant_key("chr1", 12345, "A", "G")
        assert key == "chr1-12345-A-G"

    def test_significance_mapping(self):
        """Clinical significance maps to binary labels."""
        from src.data.clinvar import SIGNIFICANCE_MAP

        assert SIGNIFICANCE_MAP["Pathogenic"] == 1
        assert SIGNIFICANCE_MAP["Benign"] == 0
        assert SIGNIFICANCE_MAP["Uncertain_significance"] == -1

    def test_review_level_ordering(self):
        """Review levels are correctly ordered."""
        from src.data.clinvar import REVIEW_LEVELS

        assert REVIEW_LEVELS["practice_guideline"] > REVIEW_LEVELS["reviewed_by_expert_panel"]
        assert REVIEW_LEVELS["reviewed_by_expert_panel"] > REVIEW_LEVELS["criteria_provided,_single_submitter"]
```

---

## First Concrete Task

**File to create:** `src/data/clinvar.py`

**Function signature:**

```python
def load_clinvar_variants(
    vcf_path: str,
    min_review_level: int = 2
) -> pd.DataFrame:
    """Load ClinVar variants from VCF file.

    Args:
        vcf_path: Path to ClinVar VCF file
        min_review_level: Minimum review confidence (0-4)

    Returns:
        DataFrame with variant_key, chrom, pos, ref, alt,
        label, review_status, gene columns
    """
```

**Starter code:**

```python
# src/data/clinvar.py
"""ClinVar variant data loader and parser."""

from pathlib import Path
import pandas as pd
from typing import Optional, List, Iterator
import logging
import gzip
import re

logger = logging.getLogger(__name__)

# ClinVar clinical significance mapping
SIGNIFICANCE_MAP = {
    "Pathogenic": 1,
    "Likely_pathogenic": 1,
    "Pathogenic/Likely_pathogenic": 1,
    "Benign": 0,
    "Likely_benign": 0,
    "Benign/Likely_benign": 0,
    "Uncertain_significance": -1,
}

# Review status confidence levels
REVIEW_LEVELS = {
    "practice_guideline": 4,
    "reviewed_by_expert_panel": 3,
    "criteria_provided,_multiple_submitters,_no_conflicts": 2,
    "criteria_provided,_single_submitter": 1,
    "no_assertion_criteria_provided": 0,
}


class ClinVarLoader:
    """Load and parse ClinVar variant classifications."""

    DOWNLOAD_URL = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz"

    def __init__(self, vcf_path: str = "data/raw/clinvar.vcf.gz"):
        self.vcf_path = Path(vcf_path)

    @staticmethod
    def make_variant_key(chrom: str, pos: int, ref: str, alt: str) -> str:
        """Create normalized variant identifier."""
        # Normalize chromosome name
        chrom = str(chrom).replace("chr", "")
        return f"chr{chrom}-{pos}-{ref}-{alt}"

    def load(
        self,
        min_review_level: int = 2,
        include_vus: bool = False
    ) -> pd.DataFrame:
        """Load ClinVar variants filtered by review status.

        Args:
            min_review_level: Minimum review confidence (0-4)
            include_vus: Whether to include variants of uncertain significance

        Returns:
            DataFrame with variant information and labels
        """
        records = []

        for record in self._iter_vcf():
            # Filter by review level
            if record["review_level"] < min_review_level:
                continue

            # Filter VUS unless requested
            if record["label"] == -1 and not include_vus:
                continue

            records.append(record)

        df = pd.DataFrame(records)
        logger.info(f"Loaded {len(df)} variants from ClinVar")

        return df

    def _iter_vcf(self) -> Iterator[dict]:
        """Iterate over VCF records."""
        open_func = gzip.open if str(self.vcf_path).endswith('.gz') else open

        with open_func(self.vcf_path, 'rt') as f:
            for line in f:
                if line.startswith('#'):
                    continue

                parts = line.strip().split('\t')
                if len(parts) < 8:
                    continue

                chrom, pos, _, ref, alt, _, _, info = parts[:8]

                # Parse INFO field
                info_dict = self._parse_info(info)

                # Get clinical significance
                clnsig = info_dict.get('CLNSIG', '')
                label = self._map_significance(clnsig)

                # Get review status
                clnrevstat = info_dict.get('CLNREVSTAT', '')
                review_level = self._map_review_status(clnrevstat)

                # Get gene
                geneinfo = info_dict.get('GENEINFO', '')
                gene = geneinfo.split(':')[0] if geneinfo else None

                yield {
                    'variant_key': self.make_variant_key(chrom, int(pos), ref, alt),
                    'chrom': chrom,
                    'pos': int(pos),
                    'ref': ref,
                    'alt': alt,
                    'label': label,
                    'review_level': review_level,
                    'gene': gene,
                    'clnsig': clnsig,
                }

    def _parse_info(self, info: str) -> dict:
        """Parse VCF INFO field into dictionary."""
        result = {}
        for item in info.split(';'):
            if '=' in item:
                key, value = item.split('=', 1)
                result[key] = value
            else:
                result[item] = True
        return result

    def _map_significance(self, clnsig: str) -> int:
        """Map clinical significance string to label."""
        for sig, label in SIGNIFICANCE_MAP.items():
            if sig.lower() in clnsig.lower():
                return label
        return -1  # Unknown/VUS

    def _map_review_status(self, clnrevstat: str) -> int:
        """Map review status to confidence level."""
        clnrevstat = clnrevstat.replace('_', ' ').lower()
        for status, level in REVIEW_LEVELS.items():
            if status.replace('_', ' ').lower() in clnrevstat:
                return level
        return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    loader = ClinVarLoader()

    # Check if file exists
    if not loader.vcf_path.exists():
        print(f"ClinVar VCF not found at {loader.vcf_path}")
        print(f"Download from: {loader.DOWNLOAD_URL}")
    else:
        df = loader.load(min_review_level=2)
        print(f"\nLoaded {len(df)} variants")
        print(f"\nLabel distribution:")
        print(df['label'].value_counts())
        print(f"\nReview level distribution:")
        print(df['review_level'].value_counts())
```

**Verification method:**

```bash
cd /Users/sakeeb/Code\ repositories/genomic-variant-prediction

# Download ClinVar (small test file first)
curl -o data/raw/clinvar_test.vcf.gz "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz"

# Test loader
python -c "
from src.data.clinvar import ClinVarLoader
loader = ClinVarLoader('data/raw/clinvar_test.vcf.gz')
df = loader.load(min_review_level=3)
print(f'Expert-reviewed variants: {len(df)}')
print(f'Pathogenic: {(df.label == 1).sum()}')
print(f'Benign: {(df.label == 0).sum()}')
"
```

**First commit message:**

```
feat(data): add ClinVar variant loader

- Implement ClinVarLoader class for VCF parsing
- Map clinical significance to binary labels
- Filter by review status confidence level
- Handle VCF INFO field parsing
```

---

## Appendix: Data Download Instructions

### ClinVar VCF

```bash
# Download ClinVar VCF (~1GB)
wget https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz \
    -O data/raw/clinvar.vcf.gz

# Download index
wget https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz.tbi \
    -O data/raw/clinvar.vcf.gz.tbi
```

### dbNSFP

Due to size (~30GB), download specific chromosomes:

```bash
# Download from: https://sites.google.com/site/jpopgen/dbNSFP
# Choose "academic" version and specific chromosomes

# After download, index with tabix:
tabix -s 1 -b 2 -e 2 dbNSFP4.4a_variant.chr1.gz
```
