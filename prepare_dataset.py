import os, random, shutil

# Create train/val folder structure
for folder in ['images/train', 'images/val', 'labels/train', 'labels/val']:
    os.makedirs(f'dataset/{folder}', exist_ok=True)

# Get all captured images
images = [f for f in os.listdir('dataset/images') if f.endswith('.jpg')]
random.shuffle(images)

# 80% Train (~48 images), 20% Val (~12 images)
val_count = int(len(images) * 0.2)
val_images = images[:val_count]
train_images = images[val_count:]

def move_files(file_list, split):
    for img_name in file_list:
        label_name = img_name.replace('.jpg', '.txt')
        
        # Move image file
        if os.path.exists(f'dataset/images/{img_name}'):
            shutil.move(f'dataset/images/{img_name}', f'dataset/images/{split}/{img_name}')
        # Move corresponding label file
        if os.path.exists(f'dataset/labels/{label_name}'):
            shutil.move(f'dataset/labels/{label_name}', f'dataset/labels/{split}/{label_name}')

move_files(train_images, 'train')
move_files(val_images, 'val')

# Build data.yaml configuration file
yaml_content = """path: /content/dataset
train: images/train
val: images/val

names:
  0: '0'
  1: '1'
  2: '2'
  3: '3'
  4: '4'
  5: '5'
  6: '6'
  7: '7'
  8: '8'
  9: '9'
  10: '.'
  11: 'A'
  12: 'V'
  13: 'U'
  14: '-'
"""

with open('dataset/data.yaml', 'w') as f:
    f.write(yaml_content)

# Zip the dataset directory
shutil.make_archive('dataset', 'zip', 'dataset')
print("Dataset successfully formatted and zipped into dataset.zip!")