import tensorflow as tf
import os
from tqdm import tqdm

# PATHS - training data gets filtered but val data remains with full set of bg images
input_path = "/home/nuitenbr/AI_Projects/ai_high_alt_detector/datasets/xView/processed/tfrecords/xview_train.record"
output_path = "/home/nuitenbr/AI_Projects/ai_high_alt_detector/datasets/xView/processed/tfrecords/xview_train_filtered.record"

print(f"🧹 Filtering {input_path}...")

# Counter
kept = 0
dropped = 0

# Writer
writer = tf.io.TFRecordWriter(output_path)
dataset = tf.data.TFRecordDataset(input_path)

# Iterate and Filter
for raw_record in tqdm(dataset, desc="Scanning"):
    example = tf.train.Example()
    example.ParseFromString(raw_record.numpy())
    
    features = example.features.feature
    
    # Check if there are boxes
    if 'image/object/bbox/xmin' in features:
        num_objects = len(features['image/object/bbox/xmin'].float_list.value)
        if num_objects > 0:
            writer.write(raw_record.numpy())
            kept += 1
        else:
            dropped += 1
    else:
        dropped += 1

writer.close()

print("-" * 30)
print(f"✅ Done!")
print(f"🗑️ Dropped (Empty): {dropped}")
print(f"💾 Kept (Useful):   {kept}")
print("-" * 30)
print(f"New dataset size: {kept} images")