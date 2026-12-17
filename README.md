# Chest X-ray Pneumonia Detection with Grad-CAM

I trained a CNN to look at a chest x-ray and say if it's normal or pneumonia, and then used
Grad-CAM to show *where* in the image it was looking. I wanted a project that mixes CS with
medicine, and the heatmap part was the interesting bit for me because a model that just says
"pneumonia 98%" isn't really useful if you can't tell why.

**Not a medical tool.** It's a student project trained on one public dataset.

![grad-cam examples](results/gradcam_examples.png)

Top row is the x-ray, bottom row is the heatmap (red = the areas that pushed the model toward
pneumonia). For the pneumonia cases it lights up the cloudy parts of the lungs. For normal ones
it stays basically blue.

## Results (test set, 624 x-rays the model never saw)

| metric | value |
|---|---|
| accuracy | 96.3% |
| ROC AUC | 0.995 |
| sensitivity (pneumonia caught) | 98.7% (385 / 390) |
| specificity (normals correctly called normal) | 92.3% (216 / 234) |

Confusion matrix and ROC curve are in `results/`. For comparison, the MedMNIST paper's ResNet-18
baseline on this same split gets about 86% accuracy, but they train from scratch and I start from
ImageNet weights, so that's most of the difference.

It makes more mistakes on normal x-rays (18 false positives) than on pneumonia ones (5 missed).
For a screening tool that direction is the better one to be wrong in, but it would still mean
extra doctor time.

I also checked that no test images are copies of training images (hashed all of them, 0 overlap),
since I was a bit suspicious when the number came out that high.

## How it works

1. **Data** (`data.py`): [PneumoniaMNIST](https://medmnist.com/) 224x224 version, which is the
   Kermany et al. pediatric chest x-ray dataset resized, with an official train/val/test split
   (4708 / 524 / 624). Label 0 = normal, 1 = pneumonia.
2. **Model** (`train.py`): ResNet-18 pretrained on ImageNet, last layer swapped for 2 classes,
   whole network fine-tuned for 8 epochs with AdamW + cosine learning rate. The training set has
   about 3x more pneumonia than normal so I weighted the loss, otherwise it can get "good" accuracy
   by just saying pneumonia a lot. I kept the epoch with the best validation AUC.
3. **Augmentation**: small rotations, small crops, brightness/contrast. I did NOT flip the images
   left/right because the heart is on one side and a flipped x-ray isn't a real x-ray.
4. **Grad-CAM** (`gradcam.py`): wrote it myself with pytorch hooks instead of using a library.
   Take the last conv layer's feature maps, backprop the pneumonia score to them, average the
   gradients to get one weight per feature map, weighted sum + ReLU, then upscale to the image size.
   I multiply the heatmap by the predicted probability, because otherwise a normal x-ray still gets
   a bright heatmap that's really just tiny noise stretched to full color (I hit this when testing).
5. **Demo** (`app.py`): Streamlit app where you pick a test image or upload your own and it shows
   the prediction and heatmap side by side.

## Running it

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# get the data (214 MB) from zenodo: https://zenodo.org/records/10519652
# download pneumoniamnist_224.npz and put it in data/

python train.py       # trains and saves models/best.pt
python evaluate.py    # test metrics + pictures in results/
streamlit run app.py  # the demo
```

Training ran on my M3 Mac using the MPS backend, about a minute per epoch.

## Things I learned / limitations

- Accuracy alone is misleading with imbalanced classes. Sensitivity and specificity tell you a lot
  more about what kind of mistakes it makes.
- All the images are from one hospital in China and are kids aged 1-5, so I wouldn't expect this
  to work as well on adult x-rays or other hospitals' machines.
- Grad-CAM is pretty blurry because layer4 is only 7x7. It shows the general area, not exact
  spots.
- Models like this can cheat by looking at things like text markers or the edges of the image.
  The heatmaps are a good way to catch that, and for the ones I looked at it was looking at the
  lungs, but I haven't checked every image.

## todo

- try a 3-class version (bacterial vs viral pneumonia), the original dataset has those labels
- test on a different dataset (maybe NIH ChestX-ray14) to see how badly it drops
- add a screenshot of the app here

## Data citation

- Kermany, D. et al. "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning." Cell, 2018.
- Yang, J. et al. "MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification." Scientific Data, 2023. (CC BY 4.0)
