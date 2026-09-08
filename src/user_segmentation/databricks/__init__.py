"""Spark/Delta layer: ingestion, point-in-time snapshots, and governed publication.

Modelling deliberately does not live here.  The population is ~100k users with six
numeric features, which is a single-node sklearn job; Spark earns its place on the
event volume upstream of that, not on the clustering itself.
"""
