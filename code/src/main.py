from pathlib import Path
from tminterface.client import run_client
import sys

from clients.replay import ReplayClient


def main():
    server_name = f"TMInterface{sys.argv[1]}" if len(sys.argv) > 1 else "TMInterface0"
    print(f"Connecting to {server_name}...")
    run_client(
        ReplayClient(
            recording_path=Path(
                r"C:\Users\chech\Documents\thesis\code\temp_experiments\example_input.csv"
            )
        ),
        server_name,
    )


if __name__ == "__main__":
    main()
