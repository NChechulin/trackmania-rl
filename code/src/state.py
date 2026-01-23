from dataclasses import dataclass
from pathlib import Path

INT16_MAX = 65536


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
            "gas": self.__rescale_float(-self.gas), # gas is negative in TM
        }

class StateWriter:
    file_path: Path
    data: list[tuple[int, InputState]]

    def __init__(self, file_path: Path):
        self.file_path = file_path
    
    def record(self, time: int, state: InputState):
        self.data.append((time, state))
    
    def flush(self):
        with open(self.file_path, "w") as f:
            for time, state in self.data:
                f.write(f"{time},{state.steer},{state.gas}\n")
        self.data.clear()
