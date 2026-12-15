# Data

The dataset is **not** stored in git (it's ~2 GB). Download it yourself:

1. Go to the
   [PlantVillage dataset on Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset).
2. Download and unzip it so you end up with class folders of images here, e.g.:

   ```
   data/
   ├── Tomato___healthy/
   │   ├── 0001.jpg
   │   └── ...
   ├── Tomato___Late_blight/
   │   └── ...
   └── ...
   ```

Each subfolder name is the **label**. The code in `src/` expects this layout.

> Tip: start with just 2–3 class folders while you get the pipeline working.
> You don't need all 54,000 images to prove it runs.
