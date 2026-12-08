
from collections import Counter
from TRajex.loaders.swe_smith import load_swe_smith
from TRajex.schema import MalformedRecord

DATA_PATH = "data/tool-00000-of-00008.parquet"

stats = Counter()
request_counts = []

for item in load_swe_smith(DATA_PATH):

    if isinstance(item, MalformedRecord):
        stats["malformed"] += 1
        print(item)
        continue

    stats["valid"] += 1
    request_counts.append(len(item.requests))

    stats["total_requests"] += len(item.requests)

print("\n========== FULL DATASET VALIDATION ==========")
print("Valid sessions:", stats["valid"])
print("Malformed sessions:", stats["malformed"])
print("Total requests:", stats["total_requests"])

if request_counts:
    print("Minimum requests:", min(request_counts))
    print("Maximum requests:", max(request_counts))
    print(
        "Average requests:",
        round(sum(request_counts) / len(request_counts), 2)
    )

