"""One Delta reference, two address forms.

The bundle passes Unity Catalog names (`catalog.schema.table`); the tests pass
filesystem paths, which is what keeps them hermetic and free of a metastore.  The
path-only Spark APIs -- `.load()`, `.save()`, `DeltaTable.forPath` -- silently accept
a UC name as a relative path and fail somewhere downstream, so every Delta access in
this package goes through the helpers here rather than choosing an API by hand.
"""

from pyspark.sql import DataFrame, DataFrameWriter, SparkSession


def is_path(ref: str) -> bool:
    """A path is absolute or carries a scheme; anything else is a catalog name."""
    return ref.startswith("/") or "://" in ref


def read(spark: SparkSession, ref: str, version: int | None = None) -> DataFrame:
    reader = spark.read.format("delta")
    if version is not None:
        reader = reader.option("versionAsOf", version)
    return reader.load(ref) if is_path(ref) else reader.table(ref)


def write(writer: DataFrameWriter, ref: str) -> None:
    if is_path(ref):
        writer.save(ref)
    else:
        writer.saveAsTable(ref)


def append(frame: DataFrame, ref: str, *, merge_schema: bool = False) -> None:
    """Append without schema drift unless a controlled table migration needs it."""
    write(
        frame.write.format("delta").mode("append").option("mergeSchema", str(merge_schema).lower()),
        ref,
    )


def exists(spark: SparkSession, ref: str) -> bool:
    from delta.tables import DeltaTable

    if is_path(ref):
        return DeltaTable.isDeltaTable(spark, ref)
    return spark.catalog.tableExists(ref)


def latest_version(spark: SparkSession, ref: str) -> int:
    """The table version a run observed, so its snapshot can be replayed exactly."""
    from delta.tables import DeltaTable

    table = DeltaTable.forPath(spark, ref) if is_path(ref) else DeltaTable.forName(spark, ref)
    return int(table.history(1).collect()[0]["version"])
