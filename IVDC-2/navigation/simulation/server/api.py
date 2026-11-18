from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import gymnasium as gym

from backend.frozen_lake import (
    train_q_learning,
    extract_greedy_policy,
    evaluate_success_rate,
)

app = FastAPI(title="FrozenLake Q-Learning API")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_FILE = PROJECT_ROOT / "frontend" / "index.html"

# Allows a separately opened frontend to call the API during development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TrainingRequest(BaseModel):
    num_episodes: int = Field(default=2000, ge=1, le=100_000)
    alpha: float = Field(default=0.1, ge=0.0, le=1.0)
    gamma: float = Field(default=0.99, ge=0.0, le=1.0)
    epsilon_start: float = Field(default=1.0, ge=0.0, le=1.0)
    epsilon_min: float = Field(default=0.05, ge=0.0, le=1.0)
    epsilon_decay: float = Field(default=0.995, ge=0.0, le=1.0)
    seed: int = 0
    max_steps: int = Field(default=200, ge=1, le=10_000)
    evaluation_episodes: int = Field(default=100, ge=1, le=10_000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def frontend():
    if not FRONTEND_FILE.is_file():
        raise HTTPException(status_code=500, detail="Frontend file is missing")
    return FileResponse(FRONTEND_FILE)


@app.post("/train")
def train(request: TrainingRequest):
    env = gym.make("FrozenLake-v1", is_slippery=False)

    try:
        q_table, reward_history = train_q_learning(
            env,
            num_episodes=request.num_episodes,
            alpha=request.alpha,
            gamma=request.gamma,
            epsilon_start=request.epsilon_start,
            epsilon_min=request.epsilon_min,
            epsilon_decay=request.epsilon_decay,
            seed=request.seed,
            max_steps=request.max_steps,
        )

        policy = extract_greedy_policy(q_table)
        success_rate = evaluate_success_rate(
            env,
            policy,
            num_episodes=request.evaluation_episodes,
            seed=request.seed,
            max_steps=request.max_steps,
        )

        # Use slices to keep the response manageable for large training runs.
        return {
            "num_states": int(env.observation_space.n),
            "num_actions": int(env.action_space.n),
            "reward_history": [float(value) for value in reward_history],
            "policy": [int(action) for action in policy],
            "q_table": q_table.tolist(),
            "success_rate": float(success_rate),
            "early_average": float(sum(reward_history[:100]) / len(reward_history[:100])),
            "late_average": float(sum(reward_history[-100:]) / len(reward_history[-100:])),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        env.close()
