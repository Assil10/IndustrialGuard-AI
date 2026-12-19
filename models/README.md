# Model artifacts

Model binaries (`*.joblib`, `*.pt`, `*.pth`, `*.h5`, `*.pkl`, `*.safetensors`) are
**not committed** to Git. They are written to:

```
models/checkpoints/     PyTorch checkpoints during training
artifacts/registry/     champion/challenger registry metadata and local artifacts
```

The registry metadata is a small JSON file that records version, metrics, gates, and
approval status; it is committed so dashboard/API behavior is reproducible without
large binary objects. To rebuild weights, run:

```powershell
python scripts/train_models.py --subset FD001
python experiments/run_experiments.py --subset FD001
```

Versioned manifests under `artifacts/registry/versions/<subset>/<version>/` bind each
model to its conformal calibration artifacts. Model binaries remain local and gitignored;
the manifest records their project-relative paths.

Never place API keys or credentials in this directory.
