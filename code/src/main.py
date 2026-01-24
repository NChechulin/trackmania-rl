from pathlib import Path
from tminterface.client import run_client
import sys

from clients import RecordClient
from clients.replay import ReplayClient


def main():
    server_name = f"TMInterface{sys.argv[1]}" if len(sys.argv) > 1 else "TMInterface0"
    print(f"Connecting to {server_name}...")

    replay = ReplayClient(
            recording_path=Path(
                r"C:\Users\chech\Documents\thesis\code\temp_experiments\user_input.pkl"
            )
        )
    # record = RecordClient(
    #     output_path=Path(r"C:\Users\chech\Documents\thesis\code\temp_experiments\user_input.pkl"),
    #     simulation_speed=1.0,
    # )


    run_client(
        replay,
        server_name,
    )


if __name__ == "__main__":
    main()
