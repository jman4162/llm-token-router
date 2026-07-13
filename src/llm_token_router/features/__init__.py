"""Feature extraction for routing predictors (SPEC §13).

The learned request/complexity/operational/historical features are not yet implemented. This module
defines the interface so predictors can depend on it now; see ``docs/roadmap.md``.
"""

from __future__ import annotations

from llm_token_router.features.extractor import FeatureExtractor, RequestFeatures

__all__ = ["FeatureExtractor", "RequestFeatures"]
