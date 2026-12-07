"""Literature ingestion: `warp-lab ingest-literature`.

``known_metrics.py`` is a citation registry for known alternative warp/
FTL-shortcut metrics (Natário, Van Den Broeck, Krasnikov, Lentz,
Bobrick-Martire); ``loader.py`` populates ``db.models.Paper`` from it and,
for the entries with a real implementation (see
``metrics/literature.py``), scores and stores them through the same
pipeline as generated candidates for direct, apples-to-apples comparison.
"""
