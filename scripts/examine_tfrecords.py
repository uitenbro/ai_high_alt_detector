import tensorflow as tf
import os

# POINT THIS TO YOUR TRAIN RECORD
record_path = "/home/nuitenbr/AI_Projects/ai_high_alt_detector/datasets/xView/processed/tfrecords/xview_train.record"

if not os.path.exists(record_path):
    print("❌ Error: File not found.")
    exit()

print(f"🔍 Scanning {record_path}...")

dataset = tf.data.TFRecordDataset(record_path)

total_images = 0
empty_images = 0
objects_found = 0

# Scan the first 1000 records
for raw_record in dataset.take(1000):
    total_images += 1
    example = tf.train.Example()
    example.ParseFromString(raw_record.numpy())
    
    # Check for groundtruth boxes
    # The feature key is usually 'image/object/bbox/xmin'
    features = example.features.feature
    if 'image/object/bbox/xmin' in features:
        num_objects = len(features['image/object/bbox/xmin'].float_list.value)
        if num_objects == 0:
            empty_images += 1
        else:
            objects_found += num_objects
            # Optional: Print when we find something
            # print(f"   Found image with {num_objects} objects.")
    else:
        empty_images += 1

print("-" * 30)
print(f"Scanned: {total_images} images")
print(f"Empty:   {empty_images} ({empty_images/total_images*100:.1f}%)")
print(f"Objects: {objects_found} total boxes")
print("-" * 30)

if empty_images / total_images > 0.90:
    print("🚨 CRITICAL: Your dataset is >90% empty space.")
    print("   The model will struggle to learn anything but 'Background'.")
else:
    print("✅ Data balance looks okay.")