# Dashboard

Run the Streamlit dashboard from the project root:

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

The sidebar offers the U-Net (ResNet-34) model; its checkpoint path is configured
internally and is not shown to users. The app uses
`results/unet_resnet34/best_model.pth`. Upload PNG, JPEG, TIFF, or BMP satellite
images, give the batch a location name, and optionally save its latitude and longitude.
The dashboard displays each original image beside its predicted five-class segmentation
map and pixel coverage chart. Each result is timestamped, and the comparison tab shows
recent assessments, a coordinate map, and vegetation/impervious-surface trends when
multiple runs are available. Sidebar thresholds raise planning alerts for low green
space or high impervious cover. Alerts are screening prompts for planners, not
automated diagnoses or regulatory findings.

The comparison tab leads with the model's best validation mIoU, pixel accuracy, derived
macro F1, validation loss, best epoch, and per-class IoU/F1 from
`results/unet_resnet34/history.csv`. Metrics cover the full validation split at the best
epoch. Per-class F1 is derived from IoU; precision and recall are not separately recorded.

## Deployment strategy

1. **Pilot locally:** validate the model and alert thresholds against labeled imagery
   from the target municipality; have planning staff review the mapped outputs.
2. **Deploy a small hosted pilot:** package the app and pinned dependencies in a
   container, store model weights in protected object storage, and use authenticated
   access for a planning team. Avoid committing large weights or sensitive imagery.
3. **Operationalize:** move session-only history to a secured database, retain image
   provenance and model version, schedule periodic imagery refreshes, and monitor
   inference errors and reviewer feedback before expanding coverage.

For the current prototype, run `streamlit run dashboard/app.py`. Its assessment history
is still limited to the active app session; a hosted service needs persistent storage
before it can support a long-running municipal monitoring program.

Class IDs follow the training setup: vegetation, water, roads, buildings, and bare soil.
Vegetation coverage is the predicted green-space percentage for each image.
