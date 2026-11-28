# snaprag-model

Model files used by `snaprag`, shipped as a package so that `pip install` is the only setup step.
You do not need to install this directly.

| | |
|---|---|
| Model | `BAAI/bge-small-en-v1.5` (English, 384 dimensions, 512-token input limit) |
| Files | Quantized ONNX port, `Qdrant/bge-small-en-v1.5-onnx-Q` |
| Revision | `aa8f8b060edb00e03bfdd08813a2949946c8ba55` |
| License | MIT, see `src/snaprag_model/MODEL_LICENSE.txt` |

## Building

The files under `src/snaprag_model/files/` are not kept in Git. Restore and verify them before building:

```
python fetch_model.py
python -m pip wheel --no-deps -w ../dist .
```

Check that the wheel is about 61 MB. A wheel of only a few KB means the model files are missing.
