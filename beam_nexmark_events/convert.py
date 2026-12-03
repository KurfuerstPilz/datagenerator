
import json
import csv
from pathlib import Path


def convert_jsonl_to_csv(
    input_file="events-00000-of-00001.json",
    output_file="events.csv"
):
    columns = [
        "event_type",
        "id", "name", "emailAddress", "creditCard",
        "city", "state", "dateTime",
        "itemName", "description", "initialBid",
        "reserve", "expires", "seller", "category",
        "auction", "bidder", "price", "extra"
    ]

    count = 0

    with open(input_file, "r", encoding="utf-8") as source, \
         open(output_file, "w", newline="", encoding="utf-8") as output:

        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()

        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue

            event = json.loads(line)

            if "emailAddress" in event:
                event_type = "PERSON"
            elif "itemName" in event:
                event_type = "AUCTION"
            elif all(k in event for k in ("auction", "bidder", "price")):
                event_type = "BID"
            else:
                raise ValueError(
                    f"Unknown event at line {line_number}: {event}"
                )

            row = {
                "event_type": event_type,
                **event
            }

            writer.writerow({
                col: row.get(col, "") for col in columns
            })

            count += 1

    print(f"Exported {count} events to {output_file}")
    return count


if __name__ == "__main__":
    convert_jsonl_to_csv()
#
