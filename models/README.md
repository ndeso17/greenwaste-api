# Model artifacts

The backend expects two ONNX files. They are intentionally kept out of git because
they are large binaries.

| File | Role | Input | Output |
| --- | --- | --- | --- |
| `best.onnx` | YOLOv8n-seg detector | `images` `float32[1,3,640,640]` | `output0` `float32[1,43,8400]`, `output1` `float32[1,32,160,160]` |
| `resnet18_model.onnx` | ResNet18 classifier | `input` `float32[batch,3,224,224]` | `logits` `float32[batch,7]` |

The detector embeds its class names in ONNX metadata:

```text
{0: 'green', 1: 'kaca', 2: 'kardus', 3: 'kertas', 4: 'logam', 5: 'organik', 6: 'plastik'}
```

`config/classes.json` maps those names to the six dashboard categories. The
classifier has no embedded labels, so the same 7-class order is used for its
logits. If your classifier was trained with a different class order, edit
`config/classes.json` (or add a separate `classifier_classes` section later).

By default the API looks in `../model` relative to the repo root:

```bash
GREENWASTE_MODEL_DIR=/absolute/path/to/model
```

You can also copy the files into this directory and set
`GREENWASTE_MODEL_DIR=./models`.
