# Concrete Crack Detection

A web app that checks a photo of a concrete surface for cracks. Upload an image or take one with your camera, and a convolutional neural network (CNN) trained on 40,000 concrete images tells you whether it sees a crack, and how sure it is.

**99.1% accuracy** on 8,000 test images the model never saw during training.

**Try it live: <https://concrete-crack-detection.onrender.com>**

> The live site runs on Render's free plan, which sleeps after 15 minutes without visitors. If it's been quiet, the first visit can take up to a minute to load.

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

The model is trained with TensorFlow, then converted to **TensorFlow Lite**. The server runs the converted model with [LiteRT](https://ai.google.dev/edge/litert), so it doesn't need TensorFlow at all. That cuts the server's memory from about 780 MB to about 145 MB, small enough for free hosting, and the converted model is only 9.7 MB, so it's included in this repo.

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

The converted TensorFlow Lite model scores the same on the test set: 99.08% (7,926 of 8,000).

### The dataset

[Concrete Crack Images for Classification](https://data.mendeley.com/datasets/5y9wdsg2zt/2) by Çağlar Fırat Özgenel (Mendeley Data, CC BY 4.0). It contains 40,000 colour images, each 227×227 pixels, split evenly between cracked (`Positive`) and uncracked (`Negative`) surfaces.

The training used the copy on Hugging Face, [`mohammadnajeeb/concrete_crack_images`](https://huggingface.co/datasets/mohammadnajeeb/concrete_crack_images), which comes already split into train, validation and test sets.

> **Best results come from close-ups.** The model learned from tight shots of concrete surfaces, so fill the frame with the area you want to check. A photo of a whole wall or building will be less reliable.

## Getting started

The trained model is included, so you can run the app straight away. Training your own is optional.

You need Python 3.11 or newer.

### Run the app

```bash
git clone https://github.com/adityasharma18/Concrete-Crack-Detection.git
cd Concrete-Crack-Detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --port 8000
```

Then open <http://localhost:8000>.

### Train your own model (optional)

Training needs TensorFlow, which is in a separate requirements file so the server stays small:

```bash
pip install -r requirements-train.txt
```

**1. Get the dataset.** Download the three splits from Hugging Face (about 245 MB) and unzip them into one folder:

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

**2. Train.** The second argument is the number of epochs. The script prints the test accuracy and saves `model/concrete_crack_model.keras`.

```bash
python train.py crack_dataset 5
```

**3. Convert for the server.** This writes `model/concrete_crack_model.tflite`, which is the file the app loads. `--check` also measures the converted model's test accuracy.

```bash
python export_tflite.py --check crack_dataset
```

The model in this repo was trained with Python 3.14 and TensorFlow 2.22.

### Windows note

On Windows PCs with **Smart App Control** turned on, both TensorFlow and LiteRT fail to load with *"An Application Control policy has blocked this file"*. If that happens, run the steps above inside WSL (Ubuntu) instead. [`serve.sh`](serve.sh) starts the app from WSL, and it opens in your Windows browser as normal:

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

**`GET /healthz`** returns `{"status": "ok"}` once the server is ready. Render uses it as a health check.

## Project structure

```
├── main.py                         FastAPI server: serves the page, /predict and /healthz
├── model/
│   └── concrete_crack_model.tflite The trained model the server loads (9.7 MB)
├── templates/index.html            The web page (HTML, CSS and JavaScript in one file)
├── static/                         Sample image and the notebook's accuracy graph
├── train.py                        Trains the CNN and saves the Keras model
├── export_tflite.py                Converts the Keras model to TensorFlow Lite
├── requirements.txt                Server dependencies (no TensorFlow)
├── requirements-train.txt          Adds TensorFlow, for training and converting
├── render.yaml, .python-version    Render deployment settings
├── Dockerfile                      Container image for other hosts
├── serve.sh                        Starts the server inside WSL
├── Concrete_Crack_Detection.ipynb  Original training notebook
└── docs/                           README screenshots
```

## Deployment

### Render

The live site runs on [Render](https://render.com)'s free plan. There are two ways to set it up.

**Option A: Blueprint (uses `render.yaml`)**

1. Sign in to Render with GitHub.
2. Choose **New → Blueprint** and pick this repository.
3. Render reads [`render.yaml`](render.yaml) and creates a web service called `concrete-crack-detection`. Select **Apply**.

**Option B: Web Service (settings entered by hand)**

A plain Web Service ignores `render.yaml`, so enter these settings yourself:

| Setting | Value |
|---|---|
| Runtime | Python 3 |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `uvicorn main:app --host 0.0.0.0 --port $PORT` |
| Health Check Path | `/healthz` |
| Instance Type | Free |

> **Check the start command.** Render may pre-fill `python app.py`, which fails with *"can't open file … app.py"* because this repo has no `app.py`. Replace it with the command above.

Either way, the first build takes a few minutes. Render picks up the Python version from [`.python-version`](.python-version) and redeploys every time `main` changes. Your app's address appears at the top of the service page, ending in `.onrender.com`.

Free services go to sleep after 15 minutes without visitors, so the first visit after a quiet spell can take up to a minute to load.

### Docker

```bash
docker build -t crack-detection .
docker run -p 8000:8000 crack-detection
```

---

<p align="center">Made with ❤️ by <strong>Aditya</strong></p>
