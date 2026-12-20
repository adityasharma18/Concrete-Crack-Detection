# Concrete Crack Detection

A web app that checks a photo of a concrete surface for cracks. Upload an image or take one with your camera, and a convolutional neural network (CNN) trained on 40,000 concrete images tells you whether it sees a crack, and how sure it is.

**99.1% accuracy** on 8,000 test images the model never saw during training.

<p>
  <img src="docs/screenshot-desktop-light.png" alt="Desktop view in light mode showing a crack detected with 100% confidence" width="68%">
  <img src="docs/screenshot-mobile-dark.png" alt="Phone view in dark mode" width="24%">
</p>

## Features

- **Upload, drag and drop, or use the camera** to add an image
- **Clear verdict** with a crack-probability bar and the 50% decision threshold marked, plus a warning when a result is borderline
- **Recent analyses** list with thumbnails and timestamps
- **Export** a PDF report, or copy the result as text
- **Dark and light modes**, following your device setting, with a toggle that remembers your choice
- Works on desktop and phones

## How it works

The browser sends the image to a small FastAPI server. The server resizes it to 150×150 pixels and runs it through the CNN, which outputs the probability of a crack. At 50% or above the result is "Crack detected".

### The model

A small CNN built with TensorFlow/Keras:

```
Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Conv2D(128) → MaxPool
→ Flatten → Dense(128) → Dense(1, sigmoid)
```

It was trained for 5 epochs on CPU, taking about 20 minutes on an 8-core laptop.

| Split | Images | Accuracy |
|---|---|---|
| Training | 24,000 | 99.4% |
| Validation | 8,000 | 98.9% |
| **Test** | **8,000** | **99.1%** |

### The dataset

[Concrete Crack Images for Classification](https://data.mendeley.com/datasets/5y9wdsg2zt/2) by Çağlar Fırat Özgenel (Mendeley Data, CC BY 4.0). It contains 40,000 colour images, each 227×227 pixels, split evenly between cracked (`Positive`) and uncracked (`Negative`) surfaces.

The training used the copy on Hugging Face, [`mohammadnajeeb/concrete_crack_images`](https://huggingface.co/datasets/mohammadnajeeb/concrete_crack_images), which comes already split into train, validation and test sets.

> **Best results come from close-ups.** The model learned from tight shots of concrete surfaces, so fill the frame with the area you want to check. A photo of a whole wall or building will be less reliable.

## Getting started

You need Python 3.10 or newer. The model in this README was trained with Python 3.14 and TensorFlow 2.22. The trained model isn't stored in this repo because it's 58 MB, so the first step is to train it.

### 1. Install

```bash
git clone https://github.com/adityasharma18/Concrete-Crack-Detection.git
cd Concrete-Crack-Detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get the dataset

Download the three splits from Hugging Face (about 245 MB) and unzip them into one folder:

```bash
mkdir crack_dataset && cd crack_dataset
for s in train validation test; do
  curl -L -o $s.zip "https://huggingface.co/datasets/mohammadnajeeb/concrete_crack_images/resolve/main/data/$s.zip"
  unzip -q $s.zip && rm $s.zip
done
cd ..
```

You should end up with this layout:

```
crack_dataset/
├── train/       Negative/  Positive/
├── validation/  Negative/  Positive/
└── test/        Negative/  Positive/
```

### 3. Train the model

```bash
python train.py crack_dataset 5
```

The second argument is the number of epochs. The script prints the test accuracy at the end and saves the model to `model/concrete_crack_model.keras`.

### 4. Run the app

```bash
uvicorn main:app --port 8000
```

Then open <http://localhost:8000>.

### Windows note

On Windows PCs with **Smart App Control** turned on, TensorFlow fails to load with *"An Application Control policy has blocked this file"*. If that happens, run the steps above inside WSL (Ubuntu) instead. [`serve.sh`](serve.sh) starts the app from WSL, and it opens in your Windows browser as normal:

```bash
wsl -d Ubuntu -- bash /mnt/c/path/to/Concrete-Crack-Detection/serve.sh
```

The script expects the virtual environment at `~/crack-venv` inside WSL. Edit the last line if yours is elsewhere.

## API

The page uses a single endpoint, and you can call it directly.

**`POST /predict`**: send an image as a base64 data URL (or bare base64).

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"image\": \"data:image/jpeg;base64,$(base64 -w0 photo.jpg)\"}"
```

Example response:

```json
{
  "crack": true,
  "label": "Crack Detected",
  "probability_crack": 0.9987,
  "confidence": 99.9
}
```

| Field | Meaning |
|---|---|
| `crack` | `true` if the crack probability is 50% or more |
| `label` | `"Crack Detected"` or `"No Crack"` |
| `probability_crack` | The model's crack probability, from 0 to 1 |
| `confidence` | How sure the model is of the label it gave, as a percentage |

Images over 15 MB, and anything that isn't a readable image, are rejected with a `400` or `413` error and a message.

## Project structure

```
├── main.py                         FastAPI server: serves the page and /predict
├── train.py                        Trains the CNN and saves the model
├── serve.sh                        Starts the server inside WSL
├── templates/index.html            The web page (HTML, CSS and JavaScript in one file)
├── static/                         Sample image and the notebook's accuracy graph
├── Concrete_Crack_Detection.ipynb  Original training notebook
├── requirements.txt
├── Dockerfile, render.yaml, Procfile   Deployment configs
└── docs/                           README screenshots
```

## Deployment

`main.py` can download the model when it starts. Upload `model/concrete_crack_model.keras` to Google Drive, share it, and set the file's ID in the `MODEL_DRIVE_ID` environment variable. Without either that or a local model file, the server won't start.

`render.yaml` and the `Dockerfile` target Python 3.10. They predate the current version of the app and haven't been tested with it.

---

<p align="center">Made with ❤️ by <strong>Aditya</strong></p>
