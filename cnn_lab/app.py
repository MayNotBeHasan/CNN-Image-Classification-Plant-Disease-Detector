"""Flask interface for the fine-tuned tomato leaf image classifier."""
import base64
from io import BytesIO
from threading import Lock
import numpy as np
import torch
from PIL import Image
from flask import Flask, request, render_template
from .data import PLANT_LABELS
from .plants import EVAL_TRANSFORM, load_trained
from .visualize import grad_cam

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
_model = None
_lock = Lock()


def get_model():
    global _model
    with _lock:
        if _model is None:
            torch.set_num_threads(min(8,torch.get_num_threads()))
            _model = load_trained()
    return _model


def image_uri(image):
    stream = BytesIO()
    image.save(stream,format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def predict_image(image):
    model = get_model()
    x = EVAL_TRANSFORM(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probabilities = model(x).softmax(1)[0].numpy()
    cam, _ = grad_cam(model,x.clone(),model.layer4[-1])
    heat = np.asarray(Image.fromarray((cam*255).astype("uint8")).resize((128,128)))
    colors = np.stack([heat, np.minimum(heat.astype(int)*2,255).astype("uint8"),
                       255-heat],axis=-1)
    overlay = Image.blend(image.convert("RGB").resize((128,128)),Image.fromarray(colors),.4)
    index = int(probabilities.argmax())
    return {"label":PLANT_LABELS[index],"confidence":float(probabilities[index]),
            "scores":list(zip(PLANT_LABELS,probabilities.tolist())),
            "original":image_uri(image.convert("RGB").resize((256,256))),
            "heatmap":image_uri(overlay)}


@app.route("/",methods=["GET","POST"])
def home():
    result, error = None, None
    if request.method == "POST":
        file = request.files.get("leaf")
        if not file or not file.filename:
            error = "Choose a leaf image first."
        else:
            try:
                with Image.open(file.stream) as image:
                    result = predict_image(image)
            except (ValueError,OSError) as exc:
                error = f"Could not process the image: {exc}"
    return render_template("index.html",result=result,error=error)


if __name__ == "__main__":
    app.run(host="127.0.0.1",port=5000)
