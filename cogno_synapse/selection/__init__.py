"""Which model a call runs on, and whose key it leaves with.

The transport (:mod:`cogno_synapse.factory`, :mod:`cogno_synapse.fallback`) builds what it is told to.
This package is the step before: it reads a tenant's choice and its stored key, and builds the backends
of a turn. Every name, list and number of a deployment is a parameter.

* :mod:`~cogno_synapse.selection.keys` — who pays for a call: the tenant's key, the platform's by a
  named rule, or a refusal;
* :mod:`~cogno_synapse.selection.origins` — whose key it was, kept on the backend and read per model;
* :mod:`~cogno_synapse.selection.build` — specs → one backend, or a chain;
* :mod:`~cogno_synapse.selection.router` — a tenant's settings → one backend per stage, and the climb
  of a hard turn;
* :mod:`~cogno_synapse.selection.floor` — a cheap cloud model in front of the floor, paid by the platform;
* :mod:`~cogno_synapse.selection.embedder` — the one embedder of a deployment.
"""

from cogno_synapse.selection.build import build_backend, build_chosen, with_effort
from cogno_synapse.selection.embedder import (
    EmbedderUnverifiedError, EmbeddingWidthError, build_embedder, embed_dimensions, embed_spec,
    verify_dimension,
)
from cogno_synapse.selection.floor import UniformLadder, cloud_first, floor_spec, platform_cloud_rung
from cogno_synapse.selection.keys import (
    PLATFORM, TENANT, ApiKeySecrets, KeyChoice, KeyRules, KeyStoreUnavailableError, SecretReader,
    choose_key, cloud_providers, key_slot, platform_origin,
)
from cogno_synapse.selection.origins import leaf_origins, origin_for, origins_of, stamp_origin
from cogno_synapse.selection.router import (
    Climb, Escalator, ModelRouter, StageKnobs, resolve_specs, resolve_temperatures,
)

__all__ = [
    "ApiKeySecrets", "Climb", "EmbedderUnverifiedError", "EmbeddingWidthError", "Escalator",
    "KeyChoice", "KeyRules", "KeyStoreUnavailableError", "ModelRouter", "PLATFORM", "SecretReader",
    "StageKnobs", "TENANT", "UniformLadder", "build_backend", "build_chosen", "build_embedder",
    "choose_key", "cloud_first", "cloud_providers", "embed_dimensions", "embed_spec", "floor_spec",
    "key_slot", "leaf_origins", "origin_for", "origins_of", "platform_cloud_rung", "platform_origin",
    "resolve_specs", "resolve_temperatures", "stamp_origin", "verify_dimension", "with_effort",
]
