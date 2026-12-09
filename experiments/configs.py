from dataclasses import dataclass, field

@dataclass
class ExperimentConfig:
    name: str
    # GridWorld parameters
    slip_prob: float = 0.0
    shift: dict | list[dict] | None = None
    max_steps: int = 200
    
    # Agent shared parameters
    gamma: float = 0.95
    eps: float = 0.1
    alpha: float = 0.1

    # Experiment loop parameters
    n_episodes: int = 200
    seeds: list[int] = field(default_factory=lambda: list(range(20)))
    results_dir: str = "results"

PRESETS = {
    "stationary_det": ExperimentConfig(
        name="stationary_det",
        slip_prob=0.0,
        shift=None,
        max_steps=200,
        n_episodes=300,
        seeds=list(range(30)),
    ),
    "stationary_slip": ExperimentConfig(
        name="stationary_slip",
        slip_prob=0.15,
        shift=None,
        max_steps=200,
        n_episodes=400,
        seeds=list(range(30)),
    ),
    "transition_shift": ExperimentConfig(
        name="transition_shift",
        slip_prob=0.0,
        shift={"type": "transition", "at_episode": 161},
        max_steps=200,
        n_episodes=300,
        seeds=list(range(30)),
    ),
     "reward_shift": ExperimentConfig(
            name="reward_shift",
            slip_prob=0.0,
            shift={"type": "reward", "at_episode": 161},
            max_steps=200,
            n_episodes=300,
            seeds=list(range(30)),
        )
}
