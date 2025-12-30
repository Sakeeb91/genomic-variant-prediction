"""Tests for data loading components."""

import pytest
from src.data.clinvar import ClinVarLoader, SIGNIFICANCE_MAP, REVIEW_LEVELS


class TestClinVarLoader:
    """Test ClinVar data loading."""

    def test_make_variant_key_with_chr_prefix(self):
        """Variant key handles chr prefix correctly."""
        key = ClinVarLoader.make_variant_key("chr1", 12345, "A", "G")
        assert key == "chr1-12345-A-G"

    def test_make_variant_key_without_chr_prefix(self):
        """Variant key adds chr prefix if missing."""
        key = ClinVarLoader.make_variant_key("1", 12345, "A", "G")
        assert key == "chr1-12345-A-G"

    def test_make_variant_key_multichar_alleles(self):
        """Variant key handles indels correctly."""
        key = ClinVarLoader.make_variant_key("chr2", 99999, "ATCG", "A")
        assert key == "chr2-99999-ATCG-A"

    def test_significance_mapping_pathogenic(self):
        """Pathogenic variants map to label 1."""
        assert SIGNIFICANCE_MAP["Pathogenic"] == 1
        assert SIGNIFICANCE_MAP["Likely_pathogenic"] == 1
        assert SIGNIFICANCE_MAP["Pathogenic/Likely_pathogenic"] == 1

    def test_significance_mapping_benign(self):
        """Benign variants map to label 0."""
        assert SIGNIFICANCE_MAP["Benign"] == 0
        assert SIGNIFICANCE_MAP["Likely_benign"] == 0
        assert SIGNIFICANCE_MAP["Benign/Likely_benign"] == 0

    def test_significance_mapping_vus(self):
        """VUS maps to label -1."""
        assert SIGNIFICANCE_MAP["Uncertain_significance"] == -1

    def test_review_level_ordering(self):
        """Review levels are correctly ordered."""
        assert REVIEW_LEVELS["practice_guideline"] == 4
        assert REVIEW_LEVELS["reviewed_by_expert_panel"] == 3
        assert REVIEW_LEVELS["criteria_provided,_multiple_submitters,_no_conflicts"] == 2
        assert REVIEW_LEVELS["criteria_provided,_single_submitter"] == 1
        assert REVIEW_LEVELS["no_assertion_criteria_provided"] == 0

    def test_review_levels_monotonic(self):
        """Higher confidence levels have higher values."""
        levels = list(REVIEW_LEVELS.values())
        assert levels == sorted(levels, reverse=True)

    def test_parse_info_field(self):
        """INFO field parsing works correctly."""
        loader = ClinVarLoader()

        info = "CLNSIG=Pathogenic;CLNREVSTAT=criteria_provided,_single_submitter;GENEINFO=BRCA1:672"
        result = loader._parse_info(info)

        assert result["CLNSIG"] == "Pathogenic"
        assert "criteria_provided" in result["CLNREVSTAT"]
        assert result["GENEINFO"] == "BRCA1:672"

    def test_map_significance_case_insensitive(self):
        """Significance mapping is case-insensitive."""
        loader = ClinVarLoader()

        assert loader._map_significance("pathogenic") == 1
        assert loader._map_significance("PATHOGENIC") == 1
        assert loader._map_significance("Pathogenic") == 1

    def test_map_significance_unknown(self):
        """Unknown significance returns -1."""
        loader = ClinVarLoader()

        assert loader._map_significance("unknown_term") == -1
        assert loader._map_significance("") == -1
