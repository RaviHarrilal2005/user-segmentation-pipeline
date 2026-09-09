"""Operator entry point for taking a published run out of serving.

Publication had no inverse. Anything that reached `segment_run_manifest` was servable
for good, so a run made to measure something rather than to serve anyone could only be
displaced by publishing another run on a later `as_of_date` -- which is not a fix, it
is a second problem. Withdrawal is append-only for the same reason publication is:
`segment_history` keeps its rows and the manifest keeps the original entry, so the
record still shows what was served and when, alongside why it stopped.
"""

import argparse

from pyspark.sql import SparkSession

from .publish_delta import TablePaths, withdraw_run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--run-id", required=True, action="append",
                        help="repeatable; withdrawn oldest-argument-first")
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()

    spark = SparkSession.builder.getOrCreate()
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    paths = TablePaths(history=args.history, manifest=args.manifest, current=args.current)

    serving = None
    for run_id in args.run_id:
        serving = withdraw_run(spark, paths, run_id, args.reason)
        print(f"WITHDRAWN run_id={run_id} reason={args.reason!r} now_serving={serving}")
    print(f"SERVING run_id={serving}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
