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
    """Load and parse ClinVar variant classifications.

    Attributes:
        vcf_path: Path to ClinVar VCF file
    """

    DOWNLOAD_URL = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz"

    def __init__(self, vcf_path: str = "data/raw/clinvar.vcf.gz"):
        self.vcf_path = Path(vcf_path)

    @staticmethod
    def make_variant_key(chrom: str, pos: int, ref: str, alt: str) -> str:
        """Create normalized variant identifier.

        Args:
            chrom: Chromosome (with or without 'chr' prefix)
            pos: Position
            ref: Reference allele
            alt: Alternate allele

        Returns:
            Normalized variant key in format chr{N}-{pos}-{ref}-{alt}
        """
        # Normalize chromosome name
        chrom = str(chrom).replace("chr", "")
        return f"chr{chrom}-{pos}-{ref}-{alt}"

    def download(self, force: bool = False) -> Path:
        """Download latest ClinVar VCF from NCBI FTP.

        Args:
            force: Re-download even if file exists

        Returns:
            Path to downloaded file
        """
        import requests

        if self.vcf_path.exists() and not force:
            logger.info(f"ClinVar VCF already exists at {self.vcf_path}")
            return self.vcf_path

        self.vcf_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Downloading ClinVar from {self.DOWNLOAD_URL}")
        response = requests.get(self.DOWNLOAD_URL, stream=True)
        response.raise_for_status()

        with open(self.vcf_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        logger.info(f"Downloaded to {self.vcf_path}")
        return self.vcf_path

    def load(
        self,
        min_review_level: int = 2,
        include_vus: bool = False,
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        """Load ClinVar variants filtered by review status.

        Args:
            min_review_level: Minimum review confidence (0-4)
                0 = no assertion criteria
                1 = single submitter
                2 = multiple submitters (default)
                3 = expert panel
                4 = practice guideline
            include_vus: Whether to include variants of uncertain significance
            limit: Maximum number of variants to load (for testing)

        Returns:
            DataFrame with columns: variant_key, chrom, pos, ref, alt,
            label, review_level, gene, clnsig
        """
        records = []

        for i, record in enumerate(self._iter_vcf()):
            if limit and i >= limit:
                break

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
        """Iterate over VCF records.

        Yields:
            Dictionary with variant information
        """
        open_func = gzip.open if str(self.vcf_path).endswith('.gz') else open

        with open_func(self.vcf_path, 'rt') as f:
            for line in f:
                if line.startswith('#'):
                    continue

                parts = line.strip().split('\t')
                if len(parts) < 8:
                    continue

                chrom, pos, _, ref, alt, _, _, info = parts[:8]

                # Skip multi-allelic for now
                if ',' in alt:
                    continue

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
        """Parse VCF INFO field into dictionary.

        Args:
            info: INFO field string from VCF

        Returns:
            Dictionary of key-value pairs
        """
        result = {}
        for item in info.split(';'):
            if '=' in item:
                key, value = item.split('=', 1)
                result[key] = value
            else:
                result[item] = True
        return result

    def _map_significance(self, clnsig: str) -> int:
        """Map clinical significance string to label.

        Args:
            clnsig: Clinical significance from ClinVar

        Returns:
            1 for pathogenic, 0 for benign, -1 for VUS/unknown
        """
        clnsig_lower = clnsig.lower()
        for sig, label in SIGNIFICANCE_MAP.items():
            if sig.lower() in clnsig_lower:
                return label
        return -1  # Unknown/VUS

    def _map_review_status(self, clnrevstat: str) -> int:
        """Map review status to confidence level.

        Args:
            clnrevstat: Review status from ClinVar

        Returns:
            Confidence level 0-4
        """
        clnrevstat_lower = clnrevstat.replace('_', ' ').lower()
        for status, level in REVIEW_LEVELS.items():
            if status.replace('_', ' ').lower() in clnrevstat_lower:
                return level
        return 0

    def get_statistics(self) -> dict:
        """Get summary statistics of loaded data.

        Returns:
            Dictionary with counts and distributions
        """
        df = self.load(min_review_level=0, include_vus=True)

        return {
            'total_variants': len(df),
            'pathogenic': (df['label'] == 1).sum(),
            'benign': (df['label'] == 0).sum(),
            'vus': (df['label'] == -1).sum(),
            'review_distribution': df['review_level'].value_counts().to_dict(),
            'unique_genes': df['gene'].nunique(),
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    loader = ClinVarLoader()

    # Check if file exists
    if not loader.vcf_path.exists():
        print(f"ClinVar VCF not found at {loader.vcf_path}")
        print(f"Download from: {loader.DOWNLOAD_URL}")
        print("\nTo download automatically:")
        print("  loader.download()")
    else:
        # Load with different filters
        print("Loading variants with different filters:\n")

        # Expert panel only
        df_expert = loader.load(min_review_level=3)
        print(f"Expert-reviewed: {len(df_expert)} variants")
        print(f"  Pathogenic: {(df_expert['label'] == 1).sum()}")
        print(f"  Benign: {(df_expert['label'] == 0).sum()}")

        # Multiple submitters
        df_multi = loader.load(min_review_level=2)
        print(f"\nMultiple submitters: {len(df_multi)} variants")
        print(f"  Pathogenic: {(df_multi['label'] == 1).sum()}")
        print(f"  Benign: {(df_multi['label'] == 0).sum()}")
