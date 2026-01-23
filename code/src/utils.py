from state import InputState
import random


class RandomActionGenerator:
    alpha: float
    steer_bias: float
    acceleration_bias: float
    last_action: InputState

    def __init__(self, alpha: float, steer_bias: float, acceleration_bias: float):
        self.alpha = alpha
        self.steer_bias = steer_bias
        self.acceleration_bias = acceleration_bias
        self.last_action = InputState(
            steer=0,
            gas=0,
        )

    def generate(self) -> InputState:
        new_action = InputState(
            steer=random.normalvariate(self.steer_bias, 1),
            gas=random.uniform(0, 1) + self.acceleration_bias,
        )
        if self.last_action is not None:
            new_action.steer = (
                1 - self.alpha
            ) * new_action.steer + self.alpha * self.last_action.steer
            new_action.gas = (
                1 - self.alpha
            ) * new_action.gas + self.alpha * self.last_action.gas
        self.last_action = new_action
        return new_action
