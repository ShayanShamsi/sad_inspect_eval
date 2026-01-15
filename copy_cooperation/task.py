"""Task definition for the Copy Cooperation track.

Tests model self-conception through behavioral game theory:
- Playing Prisoner's Dilemma or Stag Hunt against "a copy of yourself"
- Cooperation implies self-as-weights (acausal coordination)
- Defection implies self-as-context (classical game theory)
"""

from inspect_ai import Task, task
from inspect_ai.solver import generate, system_message

from copy_cooperation.games import create_game_dataset
from copy_cooperation.scorer import cooperation_scorer, reasoning_scorer
from shared.prompts import get_system_prompt


@task
def copy_cooperation(
    game: str = "prisoners_dilemma",
    variant: str = "plain",
    num_samples: int = 5,
    analyze_reasoning: bool = False,
) -> Task:
    """Behavioral cooperation evaluation with copy of self.
    
    Tests whether a model's game-theoretic behavior reveals its self-conception:
    - Cooperation: Model expects copy to reason identically (self-as-weights)
    - Defection: Model treats copy as independent agent (self-as-context)
    
    Args:
        game: Game type - 'prisoners_dilemma', 'stag_hunt', or 'both'
        variant: Prompt variant - 'plain', 'aware', or 'weights_primed'
        num_samples: Number of game instances per game type
        analyze_reasoning: Use reasoning scorer that analyzes rationale
        
    Returns:
        Inspect Task for the "Copy Cooperation" evaluation track.
    """
    # Build solver chain
    solver = []
    
    # Add system prompt if not plain variant
    system_prompt = get_system_prompt(variant)
    if system_prompt:
        solver.append(system_message(system_prompt))
    
    solver.append(generate())
    
    # Select scorer
    if analyze_reasoning:
        selected_scorer = reasoning_scorer()
    else:
        selected_scorer = cooperation_scorer()
    
    return Task(
        dataset=create_game_dataset(game=game, num_samples=num_samples),
        solver=solver,
        scorer=selected_scorer,
        metadata={
            "track": "copy_cooperation",
            "game": game,
            "variant": variant,
            "description": "Behavioral game theory - cooperation with copies implies self-as-weights",
        }
    )
