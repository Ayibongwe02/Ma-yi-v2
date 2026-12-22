"""Catalog of external resources that may contribute to chart-classifier data."""

SOURCES = [
    {
        "name": "trading-pattern-success-rates",
        "url": "https://github.com/Vivekmandal7/trading-pattern-success-rates",
        "license": "CC-BY-4.0",
        "license_verified": True,
        "format": "tabular pattern success rates",
        "chart_images": False,
        "suitable_for_direct_image_training": False,
        "use": "strategy/prior reference; retain attribution",
    },
    {
        "name": "FinVQA-Chart",
        "url": "https://github.com/LPOSP/FinVQA-Chart",
        "license": "unclear in repository (README badge only)",
        "license_verified": False,
        "format": "financial chart images and QA pairs",
        "chart_images": True,
        "suitable_for_direct_image_training": False,
        "use": "blocked pending explicit reusable license file and terms review",
    },
]
