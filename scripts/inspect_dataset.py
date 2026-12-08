
import pyarrow.parquet as pq
from collections import Counter
import json
from pathlib import Path

DATA_PATH = Path("data/tool-00000-of-00008.parquet")


def inspect_dataset():

    parquet_file = pq.ParquetFile(DATA_PATH)

    print("\n========== DATASET INFORMATION ==========")
    print("Total rows:", parquet_file.metadata.num_rows)
    print("Row groups:", parquet_file.metadata.num_row_groups)

    print("\n========== PARQUET SCHEMA ==========")
    print(parquet_file.schema)

    # Read first record
    table = parquet_file.read_row_group(0)
    record = table.slice(0, 1).to_pylist()[0]

    print("\n========== TOP-LEVEL FIELDS ==========")

    for key, value in record.items():
        if key != "messages":
            print(f"{key}: {value}")

    # Deserialize messages
    raw_messages = record["messages"]

    print("\nOriginal messages type:", type(raw_messages))

    messages = json.loads(raw_messages)

    print("Parsed messages type:", type(messages))

    print("\n========== MESSAGE ANALYSIS ==========")

    print("Total messages:", len(messages))

    # 1. Identify available fields
    all_keys = set()

    for message in messages:
        if isinstance(message, dict):
            all_keys.update(message.keys())

    print("\nAvailable message fields:")
    print(sorted(all_keys))

    # 2. Count roles and message types
    roles = Counter()
    message_types = Counter()

    for message in messages:
        if isinstance(message, dict):
            roles[message.get("role", "Unknown")] += 1
            message_types[message.get("message_type", "Unknown")] += 1

    print("\nRole distribution:")

    for role, count in roles.items():
        print(f"{role}: {count}")

    print("\nMessage type distribution:")

    for msg_type, count in message_types.items():
        print(f"{msg_type}: {count}")

    # 3. Display two samples per message type
    print("\n========== SAMPLE MESSAGES ==========")

    samples = {}

    for message in messages:
        if isinstance(message, dict):
            msg_type = message.get("message_type", "Unknown")

        if len(samples.get(msg_type, [])) < 2:
            samples.setdefault(msg_type, []).append(message)

    for msg_type, examples in samples.items():
        print(f"\n### {msg_type} ###")

        for index, message in enumerate(examples, 1):
            print(f"\nSample {index}:")

            for key, value in message.items():
                print(f"{key}: {str(value)[:300]}")



    print("\n========== DETAILED MESSAGE INSPECTION ==========")

    # Find one assistant action
    assistant_action = next(
        (
            m for m in messages
            if m.get("role") == "assistant"
            and m.get("message_type") == "action"
        ),
        None
    )

    # Find one tool observation
    tool_observation = next(
        (
        m for m in messages
        if m.get("role") == "tool"
        ),
        None
    )

    print("\n--- ASSISTANT ACTION ---")
    print(json.dumps(assistant_action, indent=2, ensure_ascii=False))

    print("\n--- TOOL RESPONSE ---")
    print(json.dumps(tool_observation, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    inspect_dataset()
