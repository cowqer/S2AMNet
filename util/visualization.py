"""Save support, query, ground truth and prediction panels."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _image(tensor):
    pixels = tensor[:3].detach().cpu().numpy().transpose(1, 2, 0)
    return np.uint8(np.clip((pixels * STD + MEAN) * 255, 0, 255))


def _overlay(image, mask, color):
    pixels = image.astype(np.float32).copy()
    mask = mask.detach().cpu().numpy().squeeze() > 0.5
    pixels[mask] = 0.55 * pixels[mask] + 0.45 * np.array(color)
    return Image.fromarray(np.uint8(pixels))


def save_episode(batch, prediction, index, directory, episode_index):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    support = batch["support_imgs"][index]
    labels = batch["support_labels"][index]
    query = _image(batch["query_img"][index])
    panels = [("Support", _overlay(_image(img), mask, (35, 65, 255)))
              for img, mask in zip(support, labels)]
    panels.extend([
        ("Query", Image.fromarray(query)),
        ("Query GT", _overlay(query, batch["query_label"][index], (255, 40, 40))),
        ("Prediction", _overlay(query, prediction[index], (255, 40, 40))),
    ])
    width, height = panels[0][1].size
    canvas = Image.new("RGB", (width * len(panels), height + 24), "white")
    draw = ImageDraw.Draw(canvas)
    for column, (title, image) in enumerate(panels):
        canvas.paste(image, (column * width, 24))
        draw.text((column * width + 5, 5), title, fill="black")
    name = Path(str(batch["query_name"][index])).stem
    class_id = int(batch["class_id"][index])
    output = directory / f"{episode_index:05d}_class{class_id}_{name}.png"
    canvas.save(output)
    return output
