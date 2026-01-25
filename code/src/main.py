from tminterface.client import run_client
import sys

from clients.feature import FeatureExtractionClient


def main():
    server_name = f"TMInterface{sys.argv[1]}" if len(sys.argv) > 1 else "TMInterface0"
    print(f"Connecting to {server_name}...")

    # recording_path = Path(
    #             r"C:\Users\chech\Documents\thesis\code\temp_experiments\user_input.pkl"
    #         )
    # action_sequence = ActionSequence.from_pickle(recording_path)
    # replay = GeneticClient(action_sequence=action_sequence, recording_path=None, simulation_speed=2.0)
    feat = FeatureExtractionClient()
    # record = RecordClient(
    #     output_path=Path(r"C:\Users\chech\Documents\thesis\code\temp_experiments\user_input.pkl"),
    #     simulation_speed=1.0,
    # )


    run_client(
        feat,
        server_name,
    )


if __name__ == "__main__":
    main()
