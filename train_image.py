"""Train the CNN (ResNet18, transfer learning) to tell REAL vs AI images.
Usage: python train_image.py --data /path/to/dataset --epochs 3
Dataset layout: either  data/train/{REAL,FAKE}  +  data/test/{REAL,FAKE}
                or just data/{real,fake}/  (auto 80/20 split).
"""
import argparse
import json
import os
import random
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def sub(ds, n):
    idx = list(range(len(ds)))
    random.Random(0).shuffle(idx)
    return Subset(ds, idx[:n])


def main():
    p = argparse.ArgumentParser(description="Train ResNet-18 Real vs AI Image Classifier")
    p.add_argument('--data', required=True, help="Path to image dataset")
    p.add_argument('--epochs', type=int, default=3, help="Number of training epochs")
    p.add_argument('--batch_size', type=int, default=64, help="Batch size for training and evaluation")
    p.add_argument('--max_train', type=int, default=20000, help="Maximum number of training images")
    p.add_argument('--max_test', type=int, default=4000, help="Maximum number of test images")
    p.add_argument('--num_workers', type=int, default=(0 if os.name == 'nt' else 2),
                   help="Number of DataLoader workers (default 0 on Windows to avoid spawn issues)")
    p.add_argument('--out', default='image_model.pt', help="Output checkpoint file")
    a = p.parse_args()

    if not os.path.exists(a.data):
        print(f"Error: Dataset directory '{a.data}' does not exist.", file=sys.stderr)
        sys.exit(1)

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {dev} (DataLoader workers: {a.num_workers})")

    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tr = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.1, 0.1),
        transforms.ToTensor(),
        norm
    ])
    te = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        norm
    ])

    train_dir = os.path.join(a.data, 'train')
    test_dir = os.path.join(a.data, 'test')

    try:
        if os.path.isdir(train_dir) and os.path.isdir(test_dir):
            f1 = datasets.ImageFolder(train_dir, tr)
            f2 = datasets.ImageFolder(test_dir, te)
            dtr, dte, classes = sub(f1, a.max_train), sub(f2, a.max_test), f1.classes
        else:
            f1 = datasets.ImageFolder(a.data, tr)
            f2 = datasets.ImageFolder(a.data, te)
            idx = list(range(len(f1)))
            random.Random(0).shuffle(idx)
            k = int(0.8 * len(idx))
            dtr = sub(Subset(f1, idx[:k]), a.max_train)
            dte = sub(Subset(f2, idx[k:]), a.max_test)
            classes = f1.classes
    except Exception as e:
        print(f"Error loading dataset from '{a.data}': {e}", file=sys.stderr)
        sys.exit(1)

    if len(classes) < 2:
        print(f"Error: Dataset must contain at least 2 classes (e.g. REAL and FAKE). Found: {classes}", file=sys.stderr)
        sys.exit(1)

    ai_idx = [i for i, c in enumerate(classes)
              if any(w in c.lower() for w in ('fake', 'ai', 'generated', 'synthetic')) and 'real' not in c.lower()]
    assert len(ai_idx) == 1, f'Could not find the AI class in {classes}; please rename folders to REAL/FAKE'
    ai_idx = ai_idx[0]
    print(f"Detected classes: {classes} | AI class index: {ai_idx} ('{classes[ai_idx]}')")

    print("Loading pretrained ResNet-18...")
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(512, 2)
    model.to(dev)

    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    L = DataLoader(dtr, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers)
    T = DataLoader(dte, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers)

    print(f"Starting training for {a.epochs} epochs ({len(dtr)} train samples, {len(dte)} test samples)...")
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for i, (x, y) in enumerate(L):
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item()
            if i % 50 == 0:
                print(f"epoch {ep+1} step {i}/{len(L)} loss {loss.item():.4f}")
        print(f"epoch {ep+1} mean loss {tot/max(len(L), 1):.4f}")

    print("Evaluating model...")
    model.eval()
    yt, yp = [], []
    with torch.no_grad():
        for x, y in T:
            yp += model(x.to(dev)).argmax(1).cpu().tolist()
            yt += y.tolist()

    acc = accuracy_score(yt, yp)
    cm = confusion_matrix(yt, yp).tolist()
    rep = classification_report(yt, yp, target_names=classes, output_dict=True)

    m = {
        'accuracy': acc,
        'confusion_matrix': cm,
        'report': rep,
        'classes': classes
    }

    print("\nClassification Report:")
    print(classification_report(yt, yp, target_names=classes))
    print(f"Confusion matrix: {cm}")
    print(f"Overall Accuracy: {acc*100:.2f}%")

    torch.save({
        'state': model.cpu().state_dict(),
        'classes': classes,
        'ai_index': ai_idx,
        'metrics': {'accuracy': acc}
    }, a.out)

    with open('metrics_image.json', 'w') as f:
        json.dump(m, f, indent=2)

    print(f"Successfully saved model to '{a.out}' and metrics to 'metrics_image.json'")


if __name__ == '__main__':
    main()
