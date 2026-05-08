from tminterface.client import run_client
from pathlib import Path
import sys

from clients.feature import FeatureExtractionClient
from clients.record import RecordClient
from clients.ddpg import DDPGClient
from clients.ppo import PPOClient
from clients.manual_drive import ManualDrive
from clients.road import RoadClient


def main():
    server_name = f"TMInterface{sys.argv[1]}" if len(sys.argv) > 1 else "TMInterface0"
    print(f"Connecting to {server_name}...")

    # recording_path = Path(
    #             r"C:\Users\chech\Documents\thesis\code\temp_experiments\user_input.pkl"
    #         )
    centerline_path = Path(
        r"C:\Users\chech\Documents\thesis\code\training-data\ai-centerline.pkl"
    )
    track_path = Path(
        r"C:\Users\chech\Documents\TmForever\Tracks\Challenges\My Challenges\AITRACK2.Challenge.Gbx"
    )
    # action_sequence = ActionSequence.from_pickle(recording_path)
    # replay = GeneticClient(action_sequence=action_sequence, recording_path=None, simulation_speed=2.0)
    # ddpg = DDPGClient(
    #     centerline_path=centerline_path,
    #     track_path=track_path,
    #     simulation_speed=3,
    #     deterministic=False,
    #     weights_path=Path(
    #         r"C:\Users\chech\Documents\thesis\code\training-data\ddpg_weights_final.pt"
    #     ),
    #     tb_log_dir=Path(r"C:\Users\chech\Documents\thesis\code\runs\tb_logs_ddpg"),
    # )
    ppo = PPOClient(
        centerline_path=centerline_path,
        track_path=track_path,
        simulation_speed=3,
        deterministic=False,
        weights_path=Path(
            r"C:\Users\chech\Documents\thesis\code\training-data\ppo_weights_final.pt"
        ),
        tb_log_dir=Path(r"C:\Users\chech\Documents\thesis\code\runs\tb_logs_ppo"),
    )
    # ppo = PPOClient(...)
    # road = RoadClient(simulation_speed=1.0)
    # feat = FeatureExtractionClient(centerline_path=centerline_path, track_path=track_path, simulation_speed=1)

    # manual = ManualDrive(
    #     centerline_path=centerline_path,
    #     track_path=track_path,
    #     simulation_speed=1.0,
    #     max_episode_time_ms=1_000_000,  # effectively disable time limit for manual driving
    # )

    # record = RecordClient(
    #     output_path=Path(
    #         r"C:\Users\chech\Documents\thesis\code\training-data\ai-user-input.pkl"
    #     ),
    #     simulation_speed=0.5,
    # )

    run_client(
        ppo,
        server_name,
    )


if __name__ == "__main__":
    main()
