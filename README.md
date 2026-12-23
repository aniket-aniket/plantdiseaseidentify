# Potato Leaf Disease Identification

A web app that classifies a photo of a potato leaf as **early blight**, **late blight** or **healthy**. A convolutional neural network does the classification, behind a FastAPI service with a React front end.

## How it works

| Part | Folder | What it does |
|---|---|---|
| Training | `training/` | TensorFlow notebook that trains the CNN on 2,152 PlantVillage images |
| Model | `saved_models/1` | The saved model that the API loads |
| API | `api/` | FastAPI service: `POST /predict` takes an image and returns the class and confidence |
| Front end | `frontend/` | React app for uploading a leaf photo and viewing the prediction |

The network has six convolution and pooling stages (183,747 parameters), takes 256 x 256 images, and uses random flips and rotations for augmentation.

## Results

After 50 epochs the notebook reports 98.4% accuracy on its test batches and 95.8% on its validation batches.

**Limitation:** the notebook splits a dataset that reshuffles on each pass, so some test images may also appear in training. Treat the accuracy as optimistic until it is measured on a fixed split. The healthy class is also small (152 images, against about 1,000 for each disease).

## Run it

The API needs a TensorFlow version that uses Keras 2 (2.15 or earlier) to load the saved model.

```bash
cd api
pip install -r requirements.txt
python main.py                # http://localhost:8000
```

In a second terminal:

```bash
cd frontend
npm install
echo "REACT_APP_API_URL=http://localhost:8000/predict" > .env
npm start                     # http://localhost:3000
```
