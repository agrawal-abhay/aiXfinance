"""Historical official subscription observations and conflict-aware summaries."""
from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from typing import Iterable

from ipo.models import (
    IPOSubscriptionObservation,
    IPOSubscriptionProviderResult,
    IPOSubscriptionSummary,
    SubscriptionCategory,
)


def summarize_subscriptions(
    observations: Iterable[IPOSubscriptionObservation],
    provider_results: Iterable[IPOSubscriptionProviderResult] = (),
) -> IPOSubscriptionSummary:
    """Keep the full series; mark competing latest observations explicitly."""
    retained = list(observations)
    warnings: list[str] = []
    for result in provider_results:
        retained.extend(result.observations)
        warnings.extend(result.warnings)
        if result.error:
            warnings.append(f"{result.provider}: {result.error}")

    ordered = tuple(
        sorted(
            retained,
            key=lambda item: (
                item.observed_at,
                item.category,
                item.exchange,
                item.provenance.provider,
            ),
        )
    )
    by_category: dict[SubscriptionCategory, list[IPOSubscriptionObservation]] = defaultdict(list)
    for item in ordered:
        by_category[item.category].append(item)

    latest: dict[SubscriptionCategory, Decimal | None] = {}
    conflicts: list[str] = []
    for category, items in by_category.items():
        latest_timestamp = max(item.observed_at for item in items)
        latest_items = [
            item for item in items if item.observed_at == latest_timestamp
        ]
        values = {
            item.subscription_multiple
            for item in latest_items
            if item.validation_status == "verified"
            and item.subscription_multiple is not None
        }
        if len(values) > 1:
            conflicts.append(
                f"Conflicting latest {category} subscription figures at "
                f"{latest_timestamp.isoformat()}."
            )
            latest[category] = None
        elif len(values) == 1:
            latest[category] = next(iter(values))
        else:
            latest[category] = None
            warnings.append(
                f"Latest {category} update has no verified subscription multiple."
            )
    return IPOSubscriptionSummary(
        observations=ordered,
        latest_by_category=latest,
        conflicts=tuple(dict.fromkeys(conflicts)),
        warnings=tuple(dict.fromkeys(warnings)),
    )
