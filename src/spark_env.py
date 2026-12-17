"""Cross-platform Spark helpers (Windows without winutils.exe)."""
import os
import sys
from pathlib import Path


def configure():
    """Set Python/Java environment variables. Call before creating a SparkSession."""
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    if os.name != "nt":
        return
    # Print a Python traceback if a Spark worker process crashes.
    os.environ.setdefault("PYSPARK_SUBMIT_ARGS",
                          "--conf spark.python.worker.faulthandler.enabled=true "
                          "--conf spark.sql.execution.pyspark.udf.faulthandler.enabled=true pyspark-shell")
    if not os.environ.get("JAVA_HOME"):
        jdks = sorted(Path(r"C:\Program Files\Java").glob("jdk-*"))
        if jdks:
            os.environ["JAVA_HOME"] = str(jdks[-1])
    # Hadoop still calls Subject.getSubject(), which JDK 23 blocks without this flag.
    if "jdk-23" in os.environ.get("JAVA_HOME", ""):
        os.environ["JDK_JAVA_OPTIONS"] = "-Djava.security.manager=allow"


def read_parquet(spark, path):
    """Read a Parquet directory by listing its files in Python.

    On Windows without hadoop.dll, Spark cannot list local directories itself.
    """
    files = sorted(str(f) for f in Path(path).rglob("*.parquet") if f.is_file())
    if not files:
        raise FileNotFoundError(f"No parquet files under {path}")
    return spark.read.parquet(*files)


def write_parquet(df, path, partition_col=None):
    """Write `df` with PyArrow inside each Spark task (no Hadoop native libraries needed).

    Produces the same directory layout as Spark's writer: path[/col=value]/part-*.parquet.
    The target directory must not already exist. Safe under task retries: a part file is named
    after its partition and only renamed into place once completely written.
    """
    root = str(path)
    os.makedirs(root)

    def _write(batches):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from pyspark import TaskContext

        writers = {}
        part = f"part-{TaskContext.get().partitionId():05d}.parquet"
        for batch in batches:
            table = pa.Table.from_batches([batch])
            if partition_col is None:
                groups = [(root, table)]
            else:
                import pyarrow.compute as pc

                col = table[partition_col]
                groups = [
                    (os.path.join(root, f"{partition_col}={v}"),
                     table.filter(pc.equal(col, v)).drop_columns([partition_col]))
                    for v in pc.unique(col).to_pylist()
                ]
            for folder, chunk in groups:
                if folder not in writers:
                    os.makedirs(folder, exist_ok=True)
                    writers[folder] = pq.ParquetWriter(
                        os.path.join(folder, part + ".tmp"), chunk.schema, compression="snappy")
                writers[folder].write_table(chunk)
        for folder, writer in writers.items():
            writer.close()
            os.replace(os.path.join(folder, part + ".tmp"), os.path.join(folder, part))
        yield pa.RecordBatch.from_pydict({"done": [1]})

    df.mapInArrow(_write, "done long").collect()
