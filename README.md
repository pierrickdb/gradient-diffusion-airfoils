# Gradient Diffusion for Airfoil Design

**Can a diffusion model learn to optimize an airfoil from fewer examples if it imitates the optimizer's individual steps instead of its final designs?**

Bachelor's thesis, ETH Zürich (IDEAL Lab, D-MAVT), 2026. Author: Pierrick de Boer. Supervisors: Prof. Mark Fuge, Cashen Diniz and Dr. Gabriel Apaza.

![Error of both models against training set size](figures/data_efficiency.png)

## Result

**Not in this constrained setting.** Predicting the final design directly was more accurate at six of the seven training set sizes, and the gap widens as data grows. The exception is 100 runs, where step prediction was slightly ahead.

| Training runs | Model A: final design | Model B: optimizer steps |
|---:|---:|---:|
| 50 | **5.73** | 6.05 |
| 100 | 4.81 | **4.65** |
| 200 | **3.44** | 4.71 |
| 748 | **2.21** | 4.51 |
| Improvement from 50 to 748 | **2.6×** | 1.34× |

Values are airfoil xy MSE × 10⁻⁵, averaged over three seeds. Model B is shown with its best rollout setting (step clipping at 0.075). [All seven sizes, the unclipped rollout and the angle-of-attack errors](results/data_efficiency.csv) are in `results/`.

## Background

Aerodynamic shape optimization is expensive, so datasets of optimized airfoils are small. [Apaza et al. (2025)](#references) showed for topology optimization that a diffusion model can learn the optimizer's steps instead. Each optimization run then yields many training pairs rather than one.

This project tests that idea on transonic airfoils, where the optimizer (SLSQP) must also satisfy lift and area constraints.

- **Model A** takes the flow conditions and an initial airfoil, and generates the optimized airfoil directly.
- **Model B** takes the flow conditions and the current airfoil, and generates the next optimizer step. The steps are applied one after another.

Both models work in the latent space of the same Bézier autoencoder and are trained on the same 935 optimization runs (748 train, 47 validation, 140 test).

![Initial, target and generated airfoils for Model A](figures/model_a_samples.png)

*Model A on three test cases: initial airfoil, optimized target and generated design.*

## Why step prediction falls short

**1. The optimizer's path is not smooth.** Consecutive steps have a median cosine similarity of 0.03, so one step says almost nothing about the direction of the next. Model A only has to learn a single direction, from start to finish.

![Cosine similarity between consecutive optimizer steps](figures/optimizer_step_direction.png)

**2. The same input can require different steps.** Part of each step depends on the optimizer's internal state, such as its active constraints and Hessian approximation. The model cannot see that state.

An oracle test points the same way: giving Model B the true step *direction* reduced its error, while giving it the true step *size* increased it.

## Limitations

- Designs were compared geometrically with the optimized targets. They were **not re-evaluated with CFD**, so the results say nothing direct about drag or lift.
- The study covers one dataset and one optimizer.
- Adding the adjoint sensitivities as model input was planned but not implemented. It is the most natural next step, because it would supply some of the missing optimizer information.

## Repository

| Folder | Content |
|---|---|
| `autoencoder/` | Bézier autoencoder shared by both models |
| `model_a/` | Direct design generation |
| `model_b/` | Optimizer-step diffusion, rollout and diagnostics |
| `data_efficiency/` | Dataset summary and evaluation plots |
| `scripts/` | Ablation study, main figure and synthetic test data |
| `results/`, `figures/` | Reported numbers and plots |

## Running the code

```bash
pip install -r requirements.txt
```

The airfoil dataset is not included. It comes from [Diniz and Fuge (2024)](#references). To check that everything runs without it, create a small synthetic dataset:

```bash
python scripts/make_synthetic_data.py --out data/synthetic
export AIRFOIL_DATA_DIR="$PWD/data/synthetic"
```

Train the shared autoencoder first, then both models:

```bash
(cd autoencoder && python -m wavy_ae.train --n_control_points 128 \
  --cp_layers 384,384,256 --w_layers 384,256 --epochs 5 \
  --output_dir outputs/wavy_ae_cp128)

N_CASES_LIST="20" SEEDS="42" EPOCHS=2 DEVICE=cpu scripts/run_ablation.sh
```

For the full study, point `AIRFOIL_DATA_DIR` to the real dataset, drop `--epochs 5` and run `scripts/run_ablation.sh` without the overrides. That is 42 training runs, and a GPU is needed. Model B's rollout error is then computed per run:

```bash
cd model_b
python -m gradient_diffusion_model.rollout --checkpoint <run folder>/best.pt --rollout_eval
```

## Credits

Parts of the autoencoder and of Model A's diffusion code build on the code published with Diniz and Fuge (2024). See [THIRD_PARTY.md](THIRD_PARTY.md).

## References

- G. Apaza et al., *Learning Gradient Descent to Improve Inverse Design Sample Efficiency in Topology Optimization*, 2025.
- C. Diniz and M. Fuge, *Optimizing Diffusion to Diffuse Optimal Designs*, AIAA SciTech Forum, 2024.
- J. Ho, A. Jain and P. Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS, 2020.
