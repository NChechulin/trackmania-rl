from dataclasses import dataclass, field
from pathlib import Path
import pickle
import pandas as pd
from tminterface.interface import SimStateData

INT16_MAX = 2**15 - 1
GAS_BIAS = 0.1
EPS = 1e-4
SAFE_ZONE = 0.5


@dataclass
class InputState:
    steer: float
    gas: float

    def __rescale_float(self, value: float) -> int:
        res = int(value * INT16_MAX)
        return min(max(res, -INT16_MAX), INT16_MAX)

    def to_tm_input(self) -> dict:
        return {
            "steer": self.__rescale_float(self.steer),
            "gas": self.__rescale_float(-self.gas - GAS_BIAS),  # gas is negative in TM
        }

    def to_binary_tm_input(self) -> dict:
        return {
            "accelerate": self.gas > SAFE_ZONE,
            "brake": self.gas < -SAFE_ZONE,
            "left": self.steer < -SAFE_ZONE,
            "right": self.steer > SAFE_ZONE,
        }

    @staticmethod
    def from_tm_input(gas: int, steer: int) -> "InputState":
        return InputState(steer=steer / INT16_MAX, gas=-gas / INT16_MAX)

    @staticmethod
    def from_tm_binary_input(
        accelerate: bool, brake: bool, left: bool, right: bool
    ) -> "InputState":
        gas = 0
        if accelerate:
            gas = +1
        elif brake:
            gas = -1

        steer = 0
        if left:
            steer = -1
        elif right:
            steer = +1

        return InputState(gas=gas, steer=steer)


@dataclass
class ReducedGameState:
    time: int
    position: (float, float, float)
    velocity: float

    @staticmethod
    def from_tm_state(tm_state: SimStateData) -> "ReducedGameState":
        return ReducedGameState(
            time=tm_state.race_time,
            position=tuple(tm_state.position),
            velocity=tm_state.velocity,
        )


@dataclass
class ActionSequence:
    actions: dict[int, InputState] = field(default_factory=dict)
    game_states: dict[int, ReducedGameState] = field(default_factory=dict)

    def append(
        self, time: int, action: InputState, game_state: ReducedGameState | None = None
    ):
        self.actions[time] = action
        self.game_states[time] = game_state

    def erase_states(self):
        self.game_states = dict()

    def strip(self, time: int):
        """Remove all inputs and states after the given time (exclusive)."""
        # Remove actions with time > given time
        self.actions = {t: action for t, action in self.actions.items() if t <= time}
        # Remove game states with time > given time
        self.game_states = {
            t: state for t, state in self.game_states.items() if t <= time
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Convert ActionSequence to DataFrame with time as index."""
        data = []
        # Get all unique times from both actions and game_states
        all_times = sorted(set(self.actions.keys()) | set(self.game_states.keys()))

        for time in all_times:
            row = {"time": time}

            # Add action data if available
            if time in self.actions:
                row["steer"] = self.actions[time].steer
                row["gas"] = self.actions[time].gas
            else:
                row["steer"] = None
                row["gas"] = None

            # Add game state data if available
            if time in self.game_states and self.game_states[time] is not None:
                game_state = self.game_states[time]
                row["position_x"] = game_state.position[0]
                row["position_y"] = game_state.position[1]
                row["position_z"] = game_state.position[2]
                row["velocity"] = game_state.velocity
            else:
                row["position_x"] = None
                row["position_y"] = None
                row["position_z"] = None
                row["velocity"] = None

            data.append(row)

        df = pd.DataFrame(data)
        df.set_index("time", inplace=True)
        return df

    def write_csv(self, path: Path):
        """Write ActionSequence to CSV file with time as index."""
        df = self.to_dataframe()
        df.to_csv(path)

    def write_pickle(self, path: Path):
        """Write ActionSequence to pickle file."""
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "ActionSequence":
        """Create ActionSequence from DataFrame with time as index."""
        actions = {}
        game_states = {}

        # Ensure time is the index
        if df.index.name != "time":
            if "time" in df.columns:
                df = df.set_index("time")
            else:
                raise ValueError("DataFrame must have 'time' as index or column")

        for time in df.index:
            # Reconstruct action if steer and gas are available
            if "steer" in df.columns and "gas" in df.columns:
                steer = df.loc[time, "steer"]
                gas = df.loc[time, "gas"]
                if pd.notna(steer) and pd.notna(gas):
                    actions[time] = InputState(steer=float(steer), gas=float(gas))

            # Reconstruct game state if position and velocity are available
            if all(
                col in df.columns
                for col in ["position_x", "position_y", "position_z", "velocity"]
            ):
                pos_x = df.loc[time, "position_x"]
                pos_y = df.loc[time, "position_y"]
                pos_z = df.loc[time, "position_z"]
                velocity = df.loc[time, "velocity"]
                if all(pd.notna(val) for val in [pos_x, pos_y, pos_z, velocity]):
                    game_states[time] = ReducedGameState(
                        time=int(time),
                        position=(float(pos_x), float(pos_y), float(pos_z)),
                        velocity=float(velocity),
                    )

        return ActionSequence(actions=actions, game_states=game_states)

    @staticmethod
    def from_csv(path: Path) -> "ActionSequence":
        """Create ActionSequence from CSV file with time as index."""
        df = pd.read_csv(path, index_col="time")
        return ActionSequence.from_dataframe(df)

    @staticmethod
    def from_pickle(path: Path) -> "ActionSequence":
        """Create ActionSequence from pickle file."""
        with open(path, "rb") as fh:
            return pickle.load(fh)
