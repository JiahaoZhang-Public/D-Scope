"""``dscope retrieve``: retrieve SAE features for a text query from a visual feature index (paper Sec. 3.2).

``--query TEXT`` retrieves with the direct query; adding ``--contrastive BASE``
retrieves with the contrastive query ``TEXT - BASE`` (raw text-encoder outputs
subtracted, see ``dscope.retrieval.query``). The text encoder is the model and
revision recorded in the index manifest. Prints the ranked matches as JSON.

``--device auto`` (the default) encodes on CUDA when a device is visible, as
the benchmark runs did (they encoded the queries on the generation GPU). CPU
and GPU text features differ in the last float32 bits, so features whose
scores are nearly tied can be ranked differently on the two devices.
"""

from __future__ import annotations

import argparse
import json

from dscope.cli._common import add_strict_command, resolve_device
from dscope.index.index import FeatureIndex
from dscope.retrieval.match import top_k_matches
from dscope.retrieval.query import ConceptQuery, RetrievalStrategy, feature_query, feature_query_embeddings
from dscope.retrieval.text import SiglipTextEncoder


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``retrieve`` command."""
    parser = add_strict_command(
        subparsers,
        "retrieve",
        help_text="Retrieve SAE features for a text query from a visual feature index.",
        handler=_retrieve,
    )
    parser.add_argument("--index", required=True, help="Feature-index manifest.json.")
    parser.add_argument("--query", required=True, help="Target concept text.")
    parser.add_argument(
        "--contrastive",
        metavar="BASE",
        help="Base concept to subtract: retrieve with the contrastive query 'QUERY - BASE'.",
    )
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument(
        "--device",
        default="auto",
        help=(
            "Text-encoder device (default: auto, CUDA when available, as in the benchmark runs). CPU and GPU "
            "encodings differ in the last bits, so nearly tied features can rank differently."
        ),
    )
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--unit-id", help="Require the index to be bound to this SAE unit.")
    parser.add_argument("--checkpoint-sha256", help="Require the index to be bound to this SAE checkpoint.")
    parser.add_argument("--index-sha256", help="Require this manifest SHA256.")


def _retrieve(args: argparse.Namespace) -> int:
    if args.top_k <= 0:
        raise SystemExit("dscope retrieve: --top-k must be positive")
    if not args.query.strip():
        raise SystemExit("dscope retrieve: --query must not be empty")
    if args.contrastive is not None and not args.contrastive.strip():
        raise SystemExit(
            "dscope retrieve: --contrastive BASE must not be empty; omit it for the direct query "
            "or give the reference concept to subtract (for example --contrastive dress)"
        )
    index = FeatureIndex.load(
        args.index,
        expected_unit_id=args.unit_id,
        expected_checkpoint_sha256=args.checkpoint_sha256,
        expected_manifest_sha256=args.index_sha256,
    )
    base = None if args.contrastive is None else args.contrastive.strip()
    case = ConceptQuery(target_concept=args.query.strip(), source_conflict_concept=base)
    strategy: RetrievalStrategy = "direct" if base is None else "contrastive"
    encoder = SiglipTextEncoder(
        model_id=index.encoder_model,
        revision=index.encoder_revision,
        device=resolve_device(args.device),
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    label = feature_query(case, strategy)
    embedding = feature_query_embeddings([case], strategy, encoder)[label]
    matches = top_k_matches(index, label, embedding, top_k=args.top_k)
    result = {
        "query": label,
        "strategy": strategy,
        "target": case.target_concept,
        "base": base,
        "unit_id": index.unit_id,
        "index_sha256": index.manifest_sha256,
        "encoder": {"model": index.encoder_model, "revision": index.encoder_revision},
        "matches": [
            {"rank": rank, "feature_id": match.feature_id, "score": match.score}
            for rank, match in enumerate(matches, start=1)
        ],
    }
    print(json.dumps(result, indent=2))
    return 0
