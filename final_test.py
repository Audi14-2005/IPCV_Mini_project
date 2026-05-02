import pickle, numpy as np
from PIL import Image
import os

with open('models/pca_model.pkl', 'rb') as f:
    pca = pickle.load(f)
with open('models/svm_model.pkl', 'rb') as f:
    svm = pickle.load(f)
with open('models/class_names.pkl', 'rb') as f:
    class_names = pickle.load(f)

allow_at_t = False
own_class_names = {'audi', 'monic', 'indra'}
own_class_margin = 0.08
own_class_abs = 0.12

print('FINAL TEST (allow_at_t = False):')
for split in ['test']:
    for subj in ['audi', 'monic', 's14', 's29']:
        d = f'dataset_processed/{split}/{subj}'
        if not os.path.exists(d):
            continue
        print(f'\n{subj}:')
        for f in sorted(os.listdir(d))[:2]:
            if not f.endswith('.png'):
                continue
            img = np.array(Image.open(f'{d}/{f}')).flatten().reshape(1, -1)
            proba = svm.predict_proba(pca.transform(img))[0]
            sorted_proba = np.sort(proba)[::-1]
            top = sorted_proba[0]
            margin = top - sorted_proba[1]

            # Get actual prediction
            pred = class_names[np.argmax(proba)]

            is_own = pred in own_class_names
            if is_own:
                passes = margin >= own_class_margin or top >= own_class_abs
            elif allow_at_t:
                passes = margin >= 0.08 or top >= 0.15
            else:
                passes = False

            res = pred if passes else 'Unknown'
            status = 'OK' if (passes and pred == subj) else 'REJECTED'
            print(f'  {f}: model={pred} -> {res} [{status}]')