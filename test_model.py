import pickle
import numpy as np
from PIL import Image
import os

with open('models/pca_model.pkl', 'rb') as f:
    pca = pickle.load(f)
with open('models/svm_model.pkl', 'rb') as f:
    svm = pickle.load(f)
with open('models/class_names.pkl', 'rb') as f:
    class_names = pickle.load(f)

print('Testing TOP predictions for audi (should ONLY be audi):')
for split in ['train', 'test']:
    subj_dir = f'dataset_processed/{split}/audi'
    if not os.path.exists(subj_dir):
        continue
    print(f'\n{split}:')
    for f in sorted(os.listdir(subj_dir))[:8]:
        if not f.endswith('.png'):
            continue
        img = np.array(Image.open(os.path.join(subj_dir, f))).flatten().reshape(1, -1)
        X_pca = pca.transform(img)
        proba = svm.predict_proba(X_pca)[0]
        top_idx = np.argmax(proba)
        top_name = class_names[top_idx]
        top_conf = proba[top_idx]
        status = 'CORRECT' if top_name == 'audi' else 'WRONG!'
        print(f'  {f}: {top_name} ({top_conf:.3f}) {status}')