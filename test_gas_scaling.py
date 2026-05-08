#!/usr/bin/env python3
import sys
sys.path.insert(0, 'code/src')
from state import InputState, INT16_MAX

# Test a few action values
test_values = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, -0.5, -1.0]
for gas in test_values:
    action = InputState(gas=gas, steer=0.0)
    tm_input = action.to_tm_input()
    print(f'gas={gas:+.2f} -> TM gas={tm_input["gas"]:+7d} (scaled: {tm_input["gas"]/INT16_MAX:+.3f})')
