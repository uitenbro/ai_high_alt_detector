import argparse
from pathlib import Path
from PIL import Image, ImageDraw

from pycoral.adapters import common, detect
from pycoral.utils.dataset import read_label_file
from pycoral.utils.edgetpu import make_interpreter


def draw_objects(draw, objs, labels):
    for obj in objs:
        bbox = obj.bbox  # (xmin, ymin, xmax, ymax)
        x0, y0, x1, y1 = bbox
        draw.rectangle((x0, y0, x1, y1), outline="red", width=2)

        label = labels.get(obj.id, obj.id)
        text = f"{label} {obj.score:.2f}"
        draw.text((x0 + 4, y0 + 4), text, fill="red")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=0.3)
    args = parser.parse_args()

    # Load interpreter
    interpreter = make_interpreter(str(args.model))
    interpreter.allocate_tensors()

    labels = read_label_file(str(args.labels))
    input_w, input_h = common.input_size(interpreter)

    image_paths = sorted(args.images.glob("*.png"))
    print(f"Found {len(image_paths)} images")

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)

    for i, img_path in enumerate(image_paths, 1):
        print(f"[{i}/{len(image_paths)}] {img_path.name}")

        image = Image.open(img_path).convert("RGB")
        resized = image.resize((input_w, input_h))

        # Run inference
        common.set_input(interpreter, resized)
        interpreter.invoke()

        objs = detect.get_objects(interpreter, args.threshold)
        print(f"  Detections: {len(objs)}")
        for o in objs:
            lbl = labels.get(o.id, o.id)
            print(f"    {lbl} ({o.id}) score={o.score:.2f} bbox={o.bbox}")

        # Annotate & save
        if args.out and len(objs)>0:
            annotated = resized.copy()
            draw = ImageDraw.Draw(annotated)
            draw_objects(draw, objs, labels)
            out_path = args.out / img_path.name
            annotated.save(out_path)
            print(f"  Saved annotated -> {out_path}")


if __name__ == "__main__":
    main()
