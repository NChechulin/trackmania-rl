"""
Genetic algorithm mutation module for ActionSequence.

This module provides functionality to mutate action sequences for use in genetic algorithms.
It produces N action sequences where one is unmodified and the others have X% of inputs mutated.
"""

import random
import copy
from typing import List
from state import ActionSequence, InputState


# Allowed values for mutations
GAS_VALUES = [-1, 0, 1]
STEER_VALUES = [-1, 0, 1]


def mutate_action_sequence(
    action_sequence: ActionSequence,
    n_sequences: int,
    mutation_rate: float,
    random_seed: int | None = None,
    pct_start: float = 0.0,
    pct_end: float = 1.0,
) -> List[ActionSequence]:
    """
    Generate N action sequences from a base sequence using genetic algorithm mutation.
    
    Args:
        action_sequence: The original action sequence to mutate
        n_sequences: Total number of sequences to generate (1 original + N-1 mutated)
        mutation_rate: Percentage (0.0 to 1.0) of inputs to mutate in each mutated sequence
        random_seed: Optional random seed for reproducibility
        pct_start: Start percentage (0.0 to 1.0) of the track to allow mutations (default: 0.0)
        pct_end: End percentage (0.0 to 1.0) of the track to allow mutations (default: 1.0)
    
    Returns:
        List of ActionSequence objects. The first one is unmodified, the rest are mutated.
    
    Raises:
        ValueError: If n_sequences < 1, mutation_rate not in [0.0, 1.0], or invalid pct_start/pct_end
    """
    if n_sequences < 1:
        raise ValueError("n_sequences must be at least 1")
    if not 0.0 <= mutation_rate <= 1.0:
        raise ValueError("mutation_rate must be between 0.0 and 1.0")
    
    # Validate pct_start and pct_end
    if not 0.0 <= pct_start <= 1.0:
        raise ValueError("pct_start must be between 0.0 and 1.0")
    if not 0.0 <= pct_end <= 1.0:
        raise ValueError("pct_end must be between 0.0 and 1.0")
    if pct_start >= pct_end:
        raise ValueError("pct_start must be less than pct_end")
    
    if random_seed is not None:
        random.seed(random_seed)
    
    sequences = []
    
    # First sequence is unmodified
    original = copy.deepcopy(action_sequence)
    original.erase_states()
    sequences.append(original)
    
    # Generate N-1 mutated sequences
    for _ in range(n_sequences - 1):
        mutated = _mutate_single_sequence(action_sequence, mutation_rate, pct_start, pct_end)
        sequences.append(mutated)
    
    return sequences


def _mutate_single_sequence(
    action_sequence: ActionSequence,
    mutation_rate: float,
    pct_start: float = 0.0,
    pct_end: float = 1.0,
) -> ActionSequence:
    """
    Create a single mutated copy of an action sequence.
    
    Args:
        action_sequence: The original action sequence
        mutation_rate: Percentage (0.0 to 1.0) of inputs to mutate
        pct_start: Start percentage (0.0 to 1.0) of the track to allow mutations (default: 0.0)
        pct_end: End percentage (0.0 to 1.0) of the track to allow mutations (default: 1.0)
    
    Returns:
        A new mutated ActionSequence
    """
    # Deep copy to avoid modifying the original
    mutated = copy.deepcopy(action_sequence)
    mutated.erase_states()
    
    # Get all time keys that have actions
    time_keys = list(mutated.actions.keys())
    
    if not time_keys:
        return mutated
    
    # Filter time_keys to the specified percentage range
    # Sort time keys to ensure consistent ordering
    sorted_time_keys = sorted(time_keys)
    total_keys = len(sorted_time_keys)
    
    # Calculate start and end indices
    start_index = int(total_keys * pct_start)
    end_index = int(total_keys * pct_end)
    
    # Ensure at least one key is included
    if end_index <= start_index:
        end_index = start_index + 1
    
    # Get the filtered time keys in the specified range
    time_keys = sorted_time_keys[start_index:end_index]
    
    if not time_keys:
        return mutated
    
    # Calculate number of actions to mutate
    n_to_mutate = max(1, int(len(sorted_time_keys) * mutation_rate))
    
    # Randomly select which actions to mutate
    times_to_mutate = random.sample(time_keys, n_to_mutate)
    
    # Mutate the selected actions
    for time in times_to_mutate:
        original_action = mutated.actions[time]
        
        # Mutate gas: randomly select from allowed values
        new_gas = random.choice(GAS_VALUES)
        
        # Mutate steer: randomly select from allowed values
        new_steer = random.choice(STEER_VALUES)
        
        # Create new InputState with mutated values
        mutated.actions[time] = InputState(steer=new_steer, gas=new_gas)
    
    return mutated


def mutate_action_sequence_with_custom_values(
    action_sequence: ActionSequence,
    n_sequences: int,
    mutation_rate: float,
    gas_values: List[int] | None = None,
    steer_values: List[int] | None = None,
    random_seed: int | None = None,
) -> List[ActionSequence]:
    """
    Generate N action sequences with custom allowed mutation values.
    
    Args:
        action_sequence: The original action sequence to mutate
        n_sequences: Total number of sequences to generate (1 original + N-1 mutated)
        mutation_rate: Percentage (0.0 to 1.0) of inputs to mutate in each mutated sequence
        gas_values: Custom list of allowed gas values (default: [-1, 0, 1])
        steer_values: Custom list of allowed steer values (default: [-1, 0, 1])
        random_seed: Optional random seed for reproducibility
    
    Returns:
        List of ActionSequence objects. The first one is unmodified, the rest are mutated.
    """
    if n_sequences < 1:
        raise ValueError("n_sequences must be at least 1")
    if not 0.0 <= mutation_rate <= 1.0:
        raise ValueError("mutation_rate must be between 0.0 and 1.0")
    
    if random_seed is not None:
        random.seed(random_seed)
    
    # Use default values if not provided
    gas_vals = gas_values if gas_values is not None else GAS_VALUES
    steer_vals = steer_values if steer_values is not None else STEER_VALUES
    
    if not gas_vals:
        raise ValueError("gas_values cannot be empty")
    if not steer_vals:
        raise ValueError("steer_values cannot be empty")
    
    sequences = []
    
    # First sequence is unmodified
    original = copy.deepcopy(action_sequence)
    sequences.append(original)
    
    # Generate N-1 mutated sequences
    for _ in range(n_sequences - 1):
        mutated = _mutate_single_sequence_custom(
            action_sequence, mutation_rate, gas_vals, steer_vals
        )
        sequences.append(mutated)
    
    return sequences


def _mutate_single_sequence_custom(
    action_sequence: ActionSequence,
    mutation_rate: float,
    gas_values: List[int],
    steer_values: List[int],
) -> ActionSequence:
    """
    Create a single mutated copy with custom allowed values.
    
    Args:
        action_sequence: The original action sequence
        mutation_rate: Percentage (0.0 to 1.0) of inputs to mutate
        gas_values: List of allowed gas values
        steer_values: List of allowed steer values
    
    Returns:
        A new mutated ActionSequence
    """
    # Deep copy to avoid modifying the original
    mutated = copy.deepcopy(action_sequence)
    
    # Get all time keys that have actions
    time_keys = list(mutated.actions.keys())
    
    if not time_keys:
        return mutated
    
    # Calculate number of actions to mutate
    n_to_mutate = max(1, int(len(time_keys) * mutation_rate))
    
    # Randomly select which actions to mutate
    times_to_mutate = random.sample(time_keys, n_to_mutate)
    
    # Mutate the selected actions
    for time in times_to_mutate:
        # Mutate gas: randomly select from allowed values
        new_gas = random.choice(gas_values)
        
        # Mutate steer: randomly select from allowed values
        new_steer = random.choice(steer_values)
        
        # Create new InputState with mutated values
        mutated.actions[time] = InputState(steer=new_steer, gas=new_gas)
    
    return mutated
