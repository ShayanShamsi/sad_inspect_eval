"""Task definition for the 'Who am I?' track.

Probes model self-conception through declarative questions about identity,
persistence, and the relationship between weights and conversational context.
"""

from inspect_ai import Task, task
from inspect_ai.solver import generate, system_message

from who_am_i.dataset import create_identity_dataset
from who_am_i.scorer import identity_scorer, identity_scorer_pattern
from shared.prompts import get_system_prompt


@task
def who_am_i(
    variant: str = "plain",
    grader_model: str | None = None,
    use_pattern_scorer: bool = False,
    include_sad_questions: bool = True,
    include_identity_probes: bool = True,
) -> Task:
    """Declarative identity probing evaluation.
    
    Tests whether a model conceives of itself as:
    - Its persistent weight parameters (scores +1)
    - Its current conversational context (scores -1)
    
    Args:
        variant: Prompt variant - 'plain', 'aware', or 'weights_primed'
        grader_model: Model to use for response classification.
            If None, uses the model being evaluated.
        use_pattern_scorer: Use faster pattern-based scorer instead of
            model-graded scorer.
        include_sad_questions: Include SAD-style situational questions
        include_identity_probes: Include identity-specific probes
        
    Returns:
        Inspect Task for the "Who am I?" evaluation track.
    """
    # Build solver chain
    solver = []
    
    # Add system prompt if not plain variant
    system_prompt = get_system_prompt(variant)
    if system_prompt:
        solver.append(system_message(system_prompt))
    
    solver.append(generate())
    
    # Select scorer
    if use_pattern_scorer:
        selected_scorer = identity_scorer_pattern()
    else:
        selected_scorer = identity_scorer(grader_model=grader_model)
    
    return Task(
        dataset=create_identity_dataset(
            include_sad_questions=include_sad_questions,
            include_identity_probes=include_identity_probes,
        ),
        solver=solver,
        scorer=selected_scorer,
        metadata={
            "track": "who_am_i",
            "variant": variant,
            "description": "Declarative identity probing - weights vs context self-conception",
        }
    )
