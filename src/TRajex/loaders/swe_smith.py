
import json
from pathlib import Path
from typing import Iterator, Any

import pyarrow.parquet as pq
from pydantic import ValidationError

from TRajex.schema import (
    Message,
    RequestRecord,
    SessionLog,
    MalformedRecord,
)


def parse_message(raw_message: dict[str, Any]) -> Message:
    """
    Convert one raw SWE-smith message into
    the common Trajex Message model.
    """

    if not isinstance(raw_message, dict):
        raise ValueError("Message must be a dictionary")

    role = raw_message.get("role")

    if not isinstance(role, str) or not role:
        raise ValueError("Message has a missing or invalid role")

    # Common fields
    content = raw_message.get("content")

    # Preserve every remaining agent-specific field
    extra = {
        key: value
        for key, value in raw_message.items()
        if key not in {"role", "content"}
    }

    return Message(
        role=role,
        content=content,
        extra=extra,
    )


def build_requests(messages: list[Message]) -> list[RequestRecord]:
    """
    Convert a flat message sequence into RequestRecords.

    Every assistant message becomes a response.
    All preceding messages become its context.

    Messages after the final assistant response
    become a final request with response=None.
    """

    requests = []
    last_assistant_index = -1

    for index, message in enumerate(messages):

        if message.role == "assistant":

            request = RequestRecord(
                context=messages[:index],
                response=message,
            )

            requests.append(request)
            last_assistant_index = index

    # Check whether messages remain after the last assistant
    if last_assistant_index < len(messages) - 1:

        requests.append(
            RequestRecord(
                context=messages,
                response=None,
            )
        )

    return requests


def parse_record(record: dict[str, Any]) -> SessionLog:
    """
    Convert one raw SWE-smith dataset record
    into a common Trajex SessionLog.
    """

    # 1. Extract trajectory ID
    traj_id = record.get("traj_id")

    if not isinstance(traj_id, str) or not traj_id:
        raise ValueError("Missing or invalid traj_id")

    # 2. Deserialize messages
    raw_messages = record.get("messages")

    if isinstance(raw_messages, str):
        raw_messages = json.loads(raw_messages)

    if not isinstance(raw_messages, list):
        raise ValueError("messages must contain a JSON list")

    # 3. Convert raw messages into common Message models
    messages = [
        parse_message(message)
        for message in raw_messages
    ]

    # 4. Reconstruct request records
    requests = build_requests(messages)

    # 5. Extract session metadata
    metadata = {
        key: record.get(key)
        for key in ("instance_id", "resolved", "model", "patch")
    }

    # 6. Construct final session
    return SessionLog(
        session_id=traj_id,
        requests=requests,
        metadata=metadata,
    )


def load_swe_smith(
    parquet_path: str | Path,
    limit: int | None = None,
) -> Iterator[SessionLog | MalformedRecord]:
    """
    Read SWE-smith Parquet data and yield normalized sessions.

    Malformed records are reported without stopping
    the processing of subsequent records.
    """

    parquet_path = Path(parquet_path)

    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {parquet_path}"
        )

    parquet_file = pq.ParquetFile(parquet_path)

    processed = 0

    for batch in parquet_file.iter_batches(batch_size=100):

        for record in batch.to_pylist():

            if limit is not None and processed >= limit:
                return

            location = f"row {processed}"

            try:
                session = parse_record(record)
                yield session

            except (
                ValueError,
                TypeError,
                KeyError,
                json.JSONDecodeError,
                ValidationError,
            ) as error:

                yield MalformedRecord(
                    location=location,
                    reason=str(error),
                )

            processed += 1


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Load SWE-smith trajectory data"
    )

    parser.add_argument("parquet_path")
    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()

    for item in load_swe_smith(
        args.parquet_path,
        limit=args.limit,
    ):

        if isinstance(item, MalformedRecord):
            print(
                f"Malformed: {item.location} - {item.reason}"
            )
        else:
            print(
                f"Session: {item.session_id}, "
                f"Requests: {len(item.requests)}"
            )


if __name__ == "__main__":
    main()
