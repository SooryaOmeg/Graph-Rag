import gzip
import json
count = 0
with gzip.open("part_0005.gz", "rt", encoding="utf-8") as f:
    for _ in f:
        count += 1

    print("Total records:", count)