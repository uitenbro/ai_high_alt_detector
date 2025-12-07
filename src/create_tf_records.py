import tensorflow as tf
import json
import os
import re
from PIL import Image
from tqdm import tqdm

# --- CONFIGURATION ---
# Adjust these paths if your folder names differ slightly
BASE_PATH = "datasets/xView"
TILES_PATH = os.path.join(BASE_PATH, "processed", "tiles")
OUTPUT_PATH = os.path.join(BASE_PATH, "processed", "tfrecords")
LABEL_MAP_PATH = "datasets_config/xview_label_map.pbtxt"

# --- HELPER FUNCTIONS (Normally from object_detection.utils) ---
def int64_feature(value):
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))

def int64_list_feature(value):
    return tf.train.Feature(int64_list=tf.train.Int64List(value=value))

def bytes_feature(value):
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))

def bytes_list_feature(value):
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=value))

def float_list_feature(value):
    return tf.train.Feature(float_list=tf.train.FloatList(value=value))

def load_label_map(pbtxt_path):
    """Parses the pbtxt file to create a dictionary mapping ID -> Name."""
    label_map = {}
    with open(pbtxt_path, 'r') as f:
        content = f.read()
        # Regex to find blocks like: item { name: 'Car' id: 1 }
        matches = re.findall(r"item\s*\{[^}]*name:\s*'([^']*)'[^}]*id:\s*(\d+)", content)
        for name, id_str in matches:
            label_map[int(id_str)] = name
    return label_map

# --- CORE CONVERSION LOGIC ---
def create_tf_example(image_path, label_path, label_map_dict):
    # 1. Load Image Data
    with tf.io.gfile.GFile(image_path, 'rb') as fid:
        encoded_jpg = fid.read()
    
    # Open with PIL to get dimensions
    image = Image.open(image_path)
    width, height = image.size
    filename = os.path.basename(image_path).encode('utf8')
    image_format = b'png'  # Assuming your tiler output PNGs

    # 2. Load Label Data
    with open(label_path, 'r') as f:
        data = json.load(f)

    xmins = []
    xmaxs = []
    ymins = []
    ymaxs = []
    classes_text = []
    classes = []

    for box in data['boxes']:
        # Your JSON format: [xmin, ymin, xmax, ymax] (absolute coords)
        # TFRecord format: [ymin, xmin, ymax, xmax] (normalized 0..1)
        
        abs_xmin, abs_ymin, abs_xmax, abs_ymax = box['bbox']
        
        # Normalize
        xmins.append(float(abs_xmin) / width)
        xmaxs.append(float(abs_xmax) / width)
        ymins.append(float(abs_ymin) / height)
        ymaxs.append(float(abs_ymax) / height)

        class_id = int(box['class_id'])
        classes.append(class_id)
        
        # Lookup class name
        class_name = label_map_dict.get(class_id, "unknown")
        classes_text.append(class_name.encode('utf8'))

    # 3. Create TF Example
    tf_example = tf.train.Example(features=tf.train.Features(feature={
        'image/height': int64_feature(height),
        'image/width': int64_feature(width),
        'image/filename': bytes_feature(filename),
        'image/source_id': bytes_feature(filename),
        'image/encoded': bytes_feature(encoded_jpg),
        'image/format': bytes_feature(image_format),
        'image/object/bbox/xmin': float_list_feature(xmins),
        'image/object/bbox/xmax': float_list_feature(xmaxs),
        'image/object/bbox/ymin': float_list_feature(ymins),
        'image/object/bbox/ymax': float_list_feature(ymaxs),
        'image/object/class/text': bytes_list_feature(classes_text),
        'image/object/class/label': int64_list_feature(classes),
    }))
    return tf_example

def main():
    # Ensure output directory exists
    if not os.path.exists(OUTPUT_PATH):
        os.makedirs(OUTPUT_PATH)
    
    # Load Label Map
    print(f"Loading label map from {LABEL_MAP_PATH}...")
    label_map = load_label_map(LABEL_MAP_PATH)
    print(f"Loaded {len(label_map)} classes.")

    splits = ['train', 'val']
    
    for split in splits:
        print(f"\nProcessing split: {split}")
        
        images_dir = os.path.join(TILES_PATH, split, "images")
        labels_dir = os.path.join(TILES_PATH, split, "labels")
        output_file = os.path.join(OUTPUT_PATH, f"xview_{split}.record")

        if not os.path.exists(images_dir):
            print(f"Skipping {split} (directory not found: {images_dir})")
            continue

        writer = tf.io.TFRecordWriter(output_file)
        
        # List all images
        files = [f for f in os.listdir(images_dir) if f.endswith('.png')]
        
        for file in tqdm(files):
            image_path = os.path.join(images_dir, file)
            # Corresponding JSON file
            label_file = file.replace('.png', '.json')
            label_path = os.path.join(labels_dir, label_file)

            if not os.path.exists(label_path):
                print(f"Warning: No label found for {file}")
                continue
            
            try:
                tf_example = create_tf_example(image_path, label_path, label_map)
                writer.write(tf_example.SerializeToString())
            except Exception as e:
                print(f"Error processing {file}: {e}")

        writer.close()
        print(f"Success! Created {output_file}")

if __name__ == '__main__':
    main()