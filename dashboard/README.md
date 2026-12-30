# Dashboard

Run the Streamlit dashboard from the project root:

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

The app defaults to `results/unet_resnet34/best_model.pth`. You can enter another
trained U-Net checkpoint path in the sidebar. Upload PNG, JPEG, TIFF, or BMP satellite
images, give the batch a location name, and optionally save its latitude and longitude.
The dashboard displays each original image beside its predicted five-class segmentation
map and pixel coverage chart. New runs are added to a session comparison by location;
comparison history lasts for the current Streamlit session.

Class IDs follow the training setup: vegetation, water, roads, buildings, and bare soil.
Vegetation coverage is the predicted green-space percentage for each image.
