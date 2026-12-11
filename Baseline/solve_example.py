import numpy as np

from nn_model import load_ensemble
from thesis_testing import exponential_decay, run_nn

model = load_ensemble()
with np.load("standardization_NN3.npz") as stats:
    result = run_nn(
        fcn=exponential_decay,
        y0=[0.75],
        t_span=(0.0, 10.0),
        tol=1e-6,
        model=model,
        train_mean=stats["mean"],
        train_std=stats["std"],
        sol_component=0,
    )

if not result["success"]:
    raise RuntimeError(result["failure"])

print("Accepted steps:", result["accepted_steps"])
print("Final state:", result["states"][-1])