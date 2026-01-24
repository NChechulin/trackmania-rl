from dataclasses import dataclass
from pathlib import Path

INT16_MAX = 65536
EPS = 1e-4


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
            "gas": self.__rescale_float(-self.gas),  # gas is negative in TM
        }

    def to_binary_tm_input(self) -> dict:
        return {
            "accelerate": self.gas > EPS,
            "brake": self.gas < -EPS,
            "left": self.steer < -EPS,
            "right": self.steer > EPS,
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


class StateWriter:
    file_path: Path
    data: list[tuple[int, InputState]]

    def __init__(self, file_path: Path):
        self.file_path = file_path
        self.data = []

    def reset(self):
        self.data = []

    def record(self, time: int, input_state: InputState, pos: tuple[float]):
        self.data.append((time, input_state, pos))

    def flush(self):
        with open(self.file_path, "w") as f:
            f.write("time,steer,gas,x,y,z\n")
            for time, state, pos in self.data:
                f.write(
                    f"{time},{state.steer},{state.gas},{pos[0]},{pos[1]},{pos[2]}\n"
                )
        self.data.clear()

    def __del__(self):
        self.flush()
