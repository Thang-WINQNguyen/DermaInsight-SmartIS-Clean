import copy
import sys
from pathlib import Path
import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models
import torchvision.transforms as T
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ai_engine.anatomical_segmenter import AnatomicalSkinSegmenter
from ai_engine.hybrid_extractor import HybridSkinFeatureExtractor

CLASSES = ["combination", "dry", "normal", "oily"]


def collect_samples(split_dir: Path):
    samples = []
    for idx, cls_name in enumerate(CLASSES):
        cls_folder = split_dir / cls_name
        if not cls_folder.exists():
            continue
        for img_path in cls_folder.glob("*.*"):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                samples.append((str(img_path), idx))
    return samples


class SkinImageDataset(Dataset):
    def __init__(self, samples: list[tuple[str, int]], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.transform(img_rgb), label


def build_backbone(num_classes: int = 4) -> nn.Module:
    weights = models.MobileNet_V3_Large_Weights.DEFAULT
    model = models.mobilenet_v3_large(weights=weights)
    # Dong bang cac tang dau, mo khoa cac tang sau de hoc ket cau lo chan long & do bong da
    for param in model.features[:8].parameters():
        param.requires_grad = False
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


def extract_hybrid_features(
    samples: list[tuple[str, int]],
    cnn_model: nn.Module,
    val_transform,
    segmenter: AnatomicalSkinSegmenter,
    phys_extractor: HybridSkinFeatureExtractor,
    device: str,
):
    cnn_model.eval()
    X_cnn_probs, X_phys, y_all = [], [], []

    for path, label in samples:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue

        # 1. Xac suat tu mang CNN da tinh chinh
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor = val_transform(img_rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = cnn_model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        # 2. 24 dac trung quang hoc vung chu T & chu U (giu nguyen sac to that)
        img_320 = cv2.resize(img, (320, 320))
        seg = segmenter.segment(img_320)
        hybrid_vec, _ = phys_extractor.extract(img_320, seg["mask_t"], seg["mask_u"], seg["mask_full"])

        X_cnn_probs.append(probs)
        X_phys.append(hybrid_vec[:24])
        y_all.append(label)

    return np.array(X_cnn_probs), np.array(X_phys), np.array(y_all)


def main():
    data_root = Path("data")
    train_samples = collect_samples(data_root / "train")
    valid_samples = collect_samples(data_root / "valid")
    test_samples = collect_samples(data_root / "test")

    if not train_samples or not test_samples:
        print("[!] Khong tim thay du lieu trong data/train hoac data/test.")
        return
    if not valid_samples:
        valid_samples = test_samples

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1/4] Khoi tao huan luyen MobileNetV3-Large tren thiet bi: {device.upper()} ({len(train_samples)} anh train)...")

    train_tf = T.Compose([
        T.ToPILImage(),
        T.RandomResizedCrop(224, scale=(0.75, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=15),
        T.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = T.Compose([
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(SkinImageDataset(train_samples, train_tf), batch_size=32, shuffle=True)
    valid_loader = DataLoader(SkinImageDataset(valid_samples, eval_tf), batch_size=32, shuffle=False)

    # Trong so nhe de tranh phat qua muc lop combination it mau
    counts = np.bincount([y for _, y in train_samples], minlength=4).astype(np.float32)
    weights = np.power(counts.max() / np.maximum(counts, 1.0), 0.35)
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)

    model = build_backbone(num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.08)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=3e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12)

    best_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    print("[2/4] Dang tinh chinh mang thi giac sau (12 epochs)...")
    for epoch in range(1, 13):
        model.train()
        total_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        # Danh gia tren tap Valid
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in valid_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        val_acc = correct / max(total, 1)
        if val_acc >= best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
        print(f"   Epoch {epoch:02d}/12 | Train Loss: {total_loss / len(train_loader):.4f} | Valid Acc: {val_acc * 100:.2f}%")

    model.load_state_dict(best_weights)

    print("[3/4] Dang dung hop Xac suat CNN + 24 Dac trung vat ly vung T/U...")
    segmenter = AnatomicalSkinSegmenter()
    phys_extractor = HybridSkinFeatureExtractor(device=device)

    X_val_cnn, X_val_phys, y_val = extract_hybrid_features(valid_samples, model, eval_tf, segmenter, phys_extractor, device)
    X_test_cnn, X_test_phys, y_test = extract_hybrid_features(test_samples, model, eval_tf, segmenter, phys_extractor, device)

    phys_scaler = StandardScaler()
    X_val_phys_s = phys_scaler.fit_transform(X_val_phys)
    X_test_phys_s = phys_scaler.transform(X_test_phys)

    meta_train_X = np.concatenate([X_val_cnn, X_val_phys_s], axis=1)
    meta_test_X = np.concatenate([X_test_cnn, X_test_phys_s], axis=1)

    meta_clf = LogisticRegression(C=0.8, max_iter=1000, random_state=42)
    meta_clf.fit(meta_train_X, y_val)

    # Ket hop mem giua mang thi giac sau (75%) va bo suy luan vat ly (25%)
    final_test_probs = 0.75 * X_test_cnn + 0.25 * meta_clf.predict_proba(meta_test_X)
    final_preds = np.argmax(final_test_probs, axis=1)

    acc = accuracy_score(y_test, final_preds) * 100
    print(f"\n[4/4] Do chinh xac Hybrid AI tren tap Test: {acc:.2f}%")
    print(classification_report(y_test, final_preds, target_names=CLASSES))

    weights_dir = Path("ai_engine/weights")
    weights_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_weights, weights_dir / "mobilenetv3_skin.pt")
    joblib.dump(
        {
            "meta_clf": meta_clf,
            "phys_scaler": phys_scaler,
            "classes": CLASSES,
            "cnn_path": str(weights_dir / "mobilenetv3_skin.pt"),
        },
        weights_dir / "hybrid_skin_model.joblib",
    )
    print("[OK] Da luu mo hinh nang cap tai ai_engine/weights/")


if __name__ == "__main__":
    main()