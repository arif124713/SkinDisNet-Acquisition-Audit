#!/usr/bin/env python3
"""Revision training runner (Results in Engineering round).

Mirrors the frozen pipeline exactly: Resize 224, ImageNet normalization, no
augmentation, Adam lr 0.0003 bs 32 (selected config), cosine LR, max 30 epochs,
early stopping patience 5 on inner-val macro-F1, normalized balanced class
weights from the training partition. Conditions differ only as specified.
Usage: python train_revision.py <experiment> [--repeats 1,2,3,4,5]
       [--data DIR] [--rev DIR] [--out DIR]
  experiment in {matchedA, matchedB, matchedB_seed2, effnet_E2A, effnet_E2B,
                 device, tuning}
Canonical names are matchedA/matchedB/matchedB_seed2 (matchedC/matchedD in
make_manifests.py are a distinct, untrained design; see docs/reproducibility.md).
Inputs: --data / $SKD_DATA (dir containing validated_merged_dataset.csv,
Preprocessed/, splits/), --rev / $SKD_REV (dir containing
device_prediction_splits.csv, matchedB_seed2_manifest.csv); if unset, a
/kaggle/input search is used as a fallback. Outputs: --out / $SKD_OUT,
default /kaggle/working/out if present, else ./out; predictions, metrics
and logs go to <out>/<experiment>/.
"""
import argparse, json, os, sys, time
from pathlib import Path
_ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
_ap.add_argument('experiment', choices=['matchedA', 'matchedB', 'matchedB_seed2',
                 'effnet_E2A', 'effnet_E2B', 'device', 'tuning'])
_ap.add_argument('--repeats', default='1,2,3,4,5',
                 help='comma-separated repeat numbers (default 1,2,3,4,5)')
_ap.add_argument('--data', default=os.environ.get('SKD_DATA'),
                 help='data dir (default: $SKD_DATA, else /kaggle/input search)')
_ap.add_argument('--rev', default=os.environ.get('SKD_REV'),
                 help='revision manifests dir (default: $SKD_REV, else /kaggle/input search)')
_ap.add_argument('--out', default=os.environ.get('SKD_OUT'),
                 help='output root (default: $SKD_OUT, else /kaggle/working/out if present, else ./out)')
_args = _ap.parse_args()
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import (resnet18, ResNet18_Weights,
                                efficientnet_b0, EfficientNet_B0_Weights)

EXP = _args.experiment
REPEATS = [int(x) for x in _args.repeats.split(',')]
import glob as _glob
def _find(marker, given):
    if given:
        return Path(given)
    hits = _glob.glob(f'/kaggle/input/**/{marker}', recursive=True)
    assert hits, (f'{marker} not found under /kaggle/input; '
                  'pass --data/--rev or set SKD_DATA/SKD_REV')
    return Path(hits[0]).parent
DATA = _find('validated_merged_dataset.csv', _args.data)
REV = _find('device_prediction_splits.csv', _args.rev)
OUT = (Path(_args.out) if _args.out else
       Path('/kaggle/working/out') if Path('/kaggle/working').is_dir()
       else Path('out')) / EXP
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ['Atopic Dermatitis', 'Contact Dermatitis', 'Eczema', 'Scabies',
           'Seborrheic Dermatitis', 'Tinea Corporis']
DEVICES = ['SM-A505F', 'realme C25s', 'iPhone 14 Pro Max']
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

merged = pd.read_csv(DATA / 'validated_merged_dataset.csv')
path_of = {r.Image_id: DATA / 'Preprocessed' / r.Folder_name / r.FileName
           for r in merged.itertuples()}
diag_of = dict(zip(merged.Image_id, merged.Diagnosis))
pat_of = dict(zip(merged.Image_id, merged.Patient_id))
seed_table = pd.read_csv(DATA / 'splits' / 'seed_table.csv')

class DS(Dataset):
    def __init__(self, image_ids, labels):
        self.ids, self.labels = list(image_ids), list(labels)
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, i):
        img = Image.open(path_of[self.ids[i]]).convert('RGB')
        return TF(img), self.labels[i]

def train_one(train_ids, train_y, val_ids, val_y, test_ids, n_classes, seed,
              arch='resnet18', lr=0.0003, bs=32, optimiser='adam'):
    torch.manual_seed(seed); np.random.seed(seed)
    g = torch.Generator(); g.manual_seed(seed)
    def loader(ids, y, shuffle):
        return DataLoader(DS(ids, y), batch_size=bs, shuffle=shuffle,
                          generator=g if shuffle else None, num_workers=2)
    train_dl, val_dl = loader(train_ids, train_y, True), loader(val_ids, val_y, False)
    counts = np.bincount(train_y, minlength=n_classes).astype(float)
    weights = len(train_y) / (n_classes * np.maximum(counts, 1))
    if arch == 'resnet18':
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = torch.nn.Linear(model.fc.in_features, n_classes)
    else:
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, n_classes)
    model.to(DEVICE)
    crit = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32).to(DEVICE))
    opt = {'adam': torch.optim.Adam, 'sgd': torch.optim.SGD}[optimiser](
        model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    best_f1, best_state, best_epoch, patience = -1.0, None, -1, 5
    history = []
    for epoch in range(30):
        model.train()
        for xb, yb in train_dl:
            opt.zero_grad()
            loss = crit(model(xb.to(DEVICE)), yb.to(DEVICE))
            loss.backward(); opt.step()
        sched.step()
        model.eval(); preds, trues = [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                preds.extend(model(xb.to(DEVICE)).argmax(1).cpu().tolist())
                trues.extend(yb.tolist())
        f1 = f1_score(trues, preds, average='macro', zero_division=0)
        history.append({'epoch': epoch, 'val_macro_f1': float(f1)})
        if f1 > best_f1 + 1e-6:
            best_f1, best_epoch, patience = f1, epoch, 5
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience -= 1
            if patience == 0:
                break
    model.load_state_dict(best_state); model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in loader(test_ids, [0] * len(test_ids), False):
            probs.append(torch.softmax(model(xb.to(DEVICE)), 1).cpu().numpy())
    return np.vstack(probs), best_epoch, float(best_f1), history

def save_pred(name, ids, probs, classes):
    df = pd.DataFrame({'Image_id': ids,
                       'Patient_id': [pat_of[i] for i in ids]})
    for j, c in enumerate(classes):
        df[f'prob_{c}'] = probs[:, j]
    df.to_csv(OUT / name, index=False)

def split_ids(arm_file, rep, fold, partition):
    sp = pd.read_csv(DATA / 'splits' / arm_file)
    cell = sp[(sp['repeat'] == rep) & (sp.fold == fold) & (sp.partition == partition)]
    return cell.Image_id.tolist()

def training_seed(exp_name, rep, fold):
    row = seed_table[(seed_table.experiment == exp_name) & (seed_table['repeat'] == rep)
                     & (seed_table.fold == fold)]
    return int(row.training_seed.iloc[0])

log = []
t0 = time.time()
if EXP in ('matchedA', 'matchedB', 'matchedB_seed2'):
    man = pd.read_csv(REV / 'matchedB_seed2_manifest.csv') if EXP == 'matchedB_seed2' else None
    for rep in REPEATS:
        for fold in range(1, 6):
            if EXP == 'matchedB_seed2':
                train_ids = man[(man['repeat'] == rep) & (man.fold == fold)].Image_id.tolist()
                val_ids = split_ids('splits_E2_armB.csv', rep, fold, 'val')
                test_ids = split_ids('splits_E2_armB.csv', rep, fold, 'test')
                seed = training_seed('E2B', rep, fold)
            else:
                arm = EXP[-1]
                f = f'splits_E2_arm{arm}_matched.csv'
                train_ids = split_ids(f, rep, fold, 'train')
                val_ids = split_ids(f, rep, fold, 'val')
                test_ids = split_ids(f, rep, fold, 'test')
                seed = training_seed(f'E2{arm}', rep, fold)
            y = lambda ids: [CLASSES.index(diag_of[i]) for i in ids]
            probs, be, bf1, hist = train_one(
                train_ids, y(train_ids), val_ids, y(val_ids), test_ids, 6, seed)
            save_pred(f'predictions_{EXP}_r{rep}_f{fold}.csv', test_ids, probs, CLASSES)
            log.append({'condition': EXP, 'repeat': rep, 'fold': fold,
                        'n_train': len(train_ids), 'best_epoch': be, 'best_val_f1': bf1,
                        'elapsed_s': round(time.time() - t0, 1)})
            print(log[-1], flush=True)
elif EXP in ('effnet_E2A', 'effnet_E2B'):
    arm = EXP.split('_')[1]
    for rep in REPEATS:
        for fold in range(1, 6):
            ids = {p: split_ids(f'splits_E2_arm{arm[-1]}.csv', rep, fold, p)
                   for p in ('train', 'val', 'test')}
            y = lambda x: [CLASSES.index(diag_of[i]) for i in x]
            probs, be, bf1, hist = train_one(
                ids['train'], y(ids['train']), ids['val'], y(ids['val']), ids['test'], 6,
                training_seed(arm, rep, fold), arch='efficientnet_b0')
            save_pred(f'predictions_{EXP}_r{rep}_f{fold}.csv', ids['test'], probs, CLASSES)
            log.append({'condition': EXP, 'repeat': rep, 'fold': fold,
                        'n_train': len(ids['train']), 'best_epoch': be, 'best_val_f1': bf1,
                        'elapsed_s': round(time.time() - t0, 1)})
            print(log[-1], flush=True)
elif EXP == 'device':
    dev = pd.read_csv(REV / 'device_prediction_splits.csv')
    dev_of = dict(zip(dev.Image_id, dev.device_label))
    for rep in REPEATS:
        for fold in range(1, 6):
            cell = dev[(dev['repeat'] == rep) & (dev.fold == fold)]
            ids = {p: cell[cell.partition == p].Image_id.tolist()
                   for p in ('train', 'val', 'test')}
            y = lambda x: [DEVICES.index(dev_of[i]) for i in x]
            probs, be, bf1, hist = train_one(
                ids['train'], y(ids['train']), ids['val'], y(ids['val']), ids['test'], 3,
                20270600 + rep * 10 + fold)
            save_pred(f'predictions_device_r{rep}_f{fold}.csv', ids['test'], probs, DEVICES)
            log.append({'condition': EXP, 'repeat': rep, 'fold': fold,
                        'n_train': len(ids['train']), 'best_epoch': be, 'best_val_f1': bf1,
                        'elapsed_s': round(time.time() - t0, 1)})
            print(log[-1], flush=True)
elif EXP == 'tuning':
    from sklearn.model_selection import StratifiedGroupKFold
    CANDIDATES = [('adam', 0.001, 32), ('adam', 0.0003, 32), ('adam', 0.001, 64),
                  ('sgd', 0.01, 32), ('sgd', 0.003, 32)]
    CELLS = [(1, 2), (2, 1), (3, 1)]  # outer E2A cells distinct from original (1,1)
    sp = pd.read_csv(DATA / 'splits' / 'splits_E2_armA.csv')
    for rep, fold in CELLS:
        tr = sp[(sp['repeat'] == rep) & (sp.fold == fold) & (sp.partition == 'train')]
        sgkf = StratifiedGroupKFold(5, shuffle=True, random_state=20270700 + rep * 10 + fold)
        inner = list(sgkf.split(tr, tr.Diagnosis, groups=tr.Patient_id))
        for ci, (optimiser, lr, bs) in enumerate(CANDIDATES):
            f1s = []
            for k, (itr, iva) in enumerate(inner):
                train_ids = tr.iloc[itr].Image_id.tolist()
                val_ids = tr.iloc[iva].Image_id.tolist()
                y = lambda x: [CLASSES.index(diag_of[i]) for i in x]
                probs, be, bf1, hist = train_one(
                    train_ids, y(train_ids), val_ids, y(val_ids), val_ids, 6,
                    20270800 + rep * 100 + fold * 10 + k,
                    lr=lr, bs=bs, optimiser=optimiser)
                pred = [CLASSES[i] for i in probs.argmax(1)]
                f1s.append(f1_score([diag_of[i] for i in val_ids], pred,
                                    average='macro', zero_division=0))
            log.append({'condition': EXP, 'outer_repeat': rep, 'outer_fold': fold,
                        'candidate_index': ci, 'optimiser': optimiser, 'lr': lr, 'bs': bs,
                        'inner_mean_macro_f1': float(np.mean(f1s)),
                        'inner_std_macro_f1': float(np.std(f1s, ddof=1)),
                        'elapsed_s': round(time.time() - t0, 1)})
            print(log[-1], flush=True)
else:
    raise ValueError(EXP)

pd.DataFrame(log).to_csv(OUT / f'{EXP}_run_log.csv', index=False)
print('DONE', EXP, 'total_s', round(time.time() - t0, 1))
