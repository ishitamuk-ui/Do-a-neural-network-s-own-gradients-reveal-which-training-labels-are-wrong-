# Do a neural network's own gradients reveal which training labels are wrong?

An experimental study.

Real datasets contain mislabeled examples, and neural networks eventually memorize them. Loss alone cannot always separate a *mislabeled* sample from a *hard but correctly labeled* one. This project tests whether the **temporal behaviour of per-sample gradients** during training carries extra information about label reliability.

**Researcher:** Ishita Mukhopadhyay
**Timeline:** December 2026 - June 2027

## Research questions

1. How do gradients behave for clean vs. incorrectly labeled samples?
2. Can gradient behaviour separate noisy samples from difficult clean samples?
3. Does temporal gradient consistency carry more information than loss or confidence alone?
4. If so, can it drive an adaptive sample-weighting mechanism?
5. Can that mechanism compete with existing noise-robust methods under controlled conditions?
6. Does it generalize across datasets and architectures?

The answers are not assumed in advance. A negative result is still a result.

## Approach

- Start with MNIST / Fashion-MNIST, small MLP and CNN models, and synthetic label noise (so the ground-truth noisy set is known).
- Record per-sample loss, confidence and gradient statistics every epoch.
- Compare gradient-based signals against loss and confidence baselines.
- Only then consider a weighting method. Report multiple seeds, ablations and failures.

## Status

- [x] Repo created
- [ ] MNIST MLP baseline, resumable training
- [ ] Per-sample gradients with `torch.func`
- [ ] Clean vs. noisy gradient plots (first RQ1 result)

## Repo layout

```
src/            training and analysis code
experiments/    experiment configs and run scripts
notebooks/      plots and exploration only
notes/log.md    research log
runs/           outputs (git-ignored)
```

## Running the baseline

```bash
pip install -r requirements.txt
python src/train_mnist.py --noise 0.2 --epochs 20 --seed 0
```

Outputs go to `runs/<run_name>/`:

- `metrics.csv`: one row per epoch (accuracies, mean loss on clean vs. flipped samples)
- `persample_epochXXX.npz`: per-sample loss, confidence and prediction for every training sample
- `noise_mask.npy`: which training labels were flipped
- `ckpt.pt`: latest checkpoint. Re-running the same command resumes from it.

On Kaggle, set Internet to On (needed for the MNIST download) and pass `--out-dir /kaggle/working/runs` so outputs persist.
