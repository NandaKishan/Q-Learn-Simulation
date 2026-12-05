# Q-LEARN starter

Real experimental Rabi + Ramsey dataset pipeline and first self-supervised dynamics model.

## Run
Activate the venv, then:

```bash
python backend/prepare_dataset.py
python backend/train_model.py
```

In another terminal (with the venv active):

```bash
uvicorn backend.server:app --reload --port 8000
```

Open http://127.0.0.1:8000

The first model is deliberately self-supervised: the experimental archives do not provide ground-truth Hamiltonian coefficients. It learns to reconstruct measured trajectories, while preserving an experiment-level train/validation/test split.

Do not describe the first model as a supervised Hamiltonian estimator yet.
