"""Load cleaned Online Retail II parquet (from `segmentation-retail fetch`) into Delta.

    segmentation-retail-load --source /Volumes/<catalog>/<schema>/<volume>/clean.parquet \
        --table <catalog>.<schema>.silver_retail_transactions

Cleaning already happened, with its audit, in `fetch`; this only moves the rows. Each
load overwrites the table, which Delta versions, so a job run still pins the exact
input it saw.
"""

import argparse

from pyspark.sql import SparkSession

from . import delta_io


def load_retail(spark: SparkSession, source: str, table: str) -> int:
    """Copy the parquet into a Delta table; returns the row count written."""
    frame = spark.read.parquet(source)
    delta_io.write(
        frame.write.format("delta").mode("overwrite").option("overwriteSchema", "true"), table
    )
    return delta_io.read(spark, table).count()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="Path to clean.parquet")
    parser.add_argument("--table", required=True, help="Unity Catalog table name or Delta path")
    args = parser.parse_args()
    spark = SparkSession.builder.getOrCreate()
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    print(f"LOADED rows={load_retail(spark, args.source, args.table)} table={args.table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
