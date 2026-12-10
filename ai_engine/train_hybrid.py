import copy
import re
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
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ai_engine.anatomical_segmenter import AnatomicalSkinSegmenter
from ai_engine.hybrid_extractor import HybridSkinFeatureExtractor

CLASSES = ["combination", "dry", "normal", "oily"]


def extract_subject_group(img_path: Path) -> str:
    """Tach ma dinh danh nguoi chup tu ten tep de gom nhom, tranh ro ri danh tinh giua cac tap."""
    stem = img_path.stem.lower()
    cleaned = re.sub(r"([_-](aug|crop|flip|rot|frame|img|view|part)?\d+)$", "", stem)
    return cleaned if cleaned else stem


def collect_samples(split_dir: Path):
    samples = []
    for idx, cls_name in enumerate(CLASSES):
        cls_folder = split_dir / cls_name
        if not cls_folder.exists():
            continue
        for img_path in cls_folder.glob("*.*"):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                group_id = f"{cls_name}_{extract_subject_group(img_path)}"
                samples.append((str(img_path), idx, group_id))
    return samples


class SkinImageDataset(Dataset):
    def __init__(self, samples: list[tuple[str, int, str]], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, _ = self.samples[idx]
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.transform(img_rgb), label


def build_backbone(num_classes: int = 4) -> nn.Module:
    weights = models.MobileNet_V3_Large_Weights.DEFAULT
    model = models.mobilenet_v3_large(weights=weights)
    for param in model.features[:8].parameters():
        param.requires_grad = False
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


def train_cnn_epoch_loop(
    train_samples: list[tuple[str, int, str]],
    val_samples: list[tuple[str, int, str]] | None,
    train_tf,
    eval_tf,
    device: str,
    epochs: int = 12,
    verbose: bool = True,
) -> nn.Module:
    train_loader = DataLoader(SkinImageDataset(train_samples, train_tf), batch_size=32, shuffle=True)
    val_loader = DataLoader(SkinImageDataset(val_samples, eval_tf), batch_size=32, shuffle=False) if val_samples else None

    counts = np.bincount([y for _, y, _ in train_samples], minlength=4).astype(np.float32)
    weights = np.power(counts.max() / np.maximum(counts, 1.0), 0.35)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32).to(device), label_smoothing=0.08)

    model = build_backbone(num_classes=4).to(device)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=3e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = -1.0
    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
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

        if val_loader is not None:
            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    preds = model(imgs).argmax(dim=1)
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)
            val_acc = correct / max(total, 1)
            if val_acc >= best_acc:
                best_acc = val_acc
                best_weights = copy.deepcopy(model.state_dict())
            if verbose:
                print(f"   Epoch {epoch:02d}/{epochs} | Train Loss: {total_loss / len(train_loader):.4f} | Valid Acc: {val_acc * 100:.2f}%")
        else:
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    return model


def predict_cnn_probs(samples: list[tuple[str, int, str]], cnn_model: nn.Module, eval_tf, device: str) -> np.ndarray:
    cnn_model.eval()
    probs_list = []
    for path, _, _ in samples:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        tensor = eval_tf(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(cnn_model(tensor), dim=1).squeeze(0).cpu().numpy()
        probs_list.append(probs)
    return np.array(probs_list)


def extract_physics_matrix(
    samples: list[tuple[str, int, str]],
    segmenter: AnatomicalSkinSegmenter,
    phys_extractor: HybridSkinFeatureExtractor,
) -> np.ndarray:
    phys_list = []
    for path, _, _ in samples:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            img = np.zeros((320, 320, 3), dtype=np.uint8)
        img_320 = cv2.resize(img, (320, 320))
        seg = segmenter.segment(img_320)
        hybrid_vec, _ = phys_extractor.extract(img_320, seg["mask_t"], seg["mask_u"], seg["mask_full"])
        phys_list.append(hybrid_vec[:24])
    return np.array(phys_list)


def main():
    data_root = Path("data")
    train_samples = collect_samples(data_root / "train")
    valid_samples = collect_samples(data_root / "valid")
    test_samples = collect_samples(data_root / "test")

    if not train_samples or not test_samples:
        print("[!] Khong tim thay du lieu trong data/train hoac data/test.")
        return

    # Kiem tra chong lan nhom nguoi chup giua cac tap
    train_groups = {g for _, _, g in train_samples}
    valid_groups = {g for _, _, g in valid_samples}
    test_groups = {g for _, _, g in test_samples}
    overlap = len(train_groups & test_groups) + len(valid_groups & test_groups)
    print(f"[INFO] Kiem tra tach nhom doi tuong (Subject Isolation): {overlap} nhom trung lap voi tap Test.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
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

    # 1. Tao du doan Out-of-Fold (OOF) tren tap Train theo nhom nguoi (khong dung den Valid/Test)
    print("[1/4] Dang tao du doan Out-of-Fold (3-Fold StratifiedGroupKFold) tren tap Train...")
    y_train = np.array([y for _, y, _ in train_samples])
    groups_train = np.array([g for _, _, g in train_samples])
    oof_cnn_probs = np.zeros((len(train_samples), 4), dtype=np.float32)

    sgkf = StratifiedGroupKFold(n_splits=3)
    for fold, (tr_idx, oof_idx) in enumerate(sgkf.split(train_samples, y_train, groups_train), start=1):
        print(f"   -> Dang chay Fold {fold}/3...")
        fold_tr = [train_samples[i] for i in tr_idx]
        fold_oof = [train_samples[i] for i in oof_idx]
        fold_model = train_cnn_epoch_loop(fold_tr, None, train_tf, eval_tf, device, epochs=8, verbose=False)
        oof_cnn_probs[oof_idx] = predict_cnn_probs(fold_oof, fold_model, eval_tf, device)

    # 2. Huan luyen CNN chinh tren tap Train va chi dung Valid de chon epoch tot nhat
    print("[2/4] Dang huan luyen MobileNetV3-Large chinh (tap Valid chi dung chon checkpoint)...")
    cnn_model = train_cnn_epoch_loop(
        train_samples, valid_samples if valid_samples else None, train_tf, eval_tf, device, epochs=12, verbose=True
    )

    # 3. Trich xuat dac trung vat ly vung T/U & Huan luyen Meta-Classifier hoan toan tren tap Train
    print("[3/4] Dang huan luyen bo dung hop Meta-Classifier tren du lieu OOF cua tap Train...")
    segmenter = AnatomicalSkinSegmenter()
    phys_extractor = HybridSkinFeatureExtractor(device=device)

    X_train_phys = extract_physics_matrix(train_samples, segmenter, phys_extractor)
    X_test_phys = extract_physics_matrix(test_samples, segmenter, phys_extractor)
    y_test = np.array([y for _, y, _ in test_samples])

    phys_scaler = StandardScaler()
    X_train_phys_s = phys_scaler.fit_transform(X_train_phys)
    X_test_phys_s = phys_scaler.transform(X_test_phys)

    # Mo hinh don le 1: Chi dung 24 dac trung vat ly vung T/U
    phys_only_clf = LogisticRegression(C=0.8, max_iter=1000, random_state=42)
    phys_only_clf.fit(X_train_phys_s, y_train)
    probs_phys_test = phys_only_clf.predict_proba(X_test_phys_s)

    # Mo hinh don le 2: Chi dung CNN
    probs_cnn_test = predict_cnn_probs(test_samples, cnn_model, eval_tf, device)

    # Mo hinh 3: Hybrid Fusion (huan luyen tren OOF CNN + Physics cua tap Train)
    meta_train_X = np.concatenate([oof_cnn_probs, X_train_phys_s], axis=1)
    meta_test_X = np.concatenate([probs_cnn_test, X_test_phys_s], axis=1)
    meta_clf = LogisticRegression(C=0.8, max_iter=1000, random_state=42)
    meta_clf.fit(meta_train_X, y_train)
    probs_hybrid_test = 0.75 * probs_cnn_test + 0.25 * meta_clf.predict_proba(meta_test_X)

    # 4. In bang so sanh 3 mo hinh tren tap Test doc lap
    print("\n[4/4] BANG SO SANH HIEU NANG TREN TAP TEST DOC LAP (ABLATION STUDY):")
    print("| Mo hinh danh gia | Accuracy (%) | Macro F1 | Weighted F1 |")
    print("| :--- | :---: | :---: | :---: |")
    for name, probs in [
        ("1. Chi dung chi so vat ly vung T/U (24 features)", probs_phys_test),
        ("2. Chi dung mang thi giac sau (MobileNetV3-Large)", probs_cnn_test),
        ("3. Mo hinh Lai (Hybrid Fusion: CNN + Vung T/U)", probs_hybrid_test),
    ]:
        preds = np.argmax(probs, axis=1)
        acc = accuracy_score(y_test, preds) * 100
        mf1 = f1_score(y_test, preds, average="macro")
        wf1 = f1_score(y_test, preds, average="weighted")
        print(f"| {name:<48} | {acc:>10.2f}% | {mf1:>8.4f} | {wf1:>11.4f} |")

    final_preds = np.argmax(probs_hybrid_test, axis=1)
    print("\nChi tiet tung lop cua Mo hinh Lai (Hybrid Fusion):")
    print(classification_report(y_test, final_preds, target_names=CLASSES))

    weights_dir = Path("ai_engine/weights")
    weights_dir.mkdir(parents=True, exist_ok=True)
    torch.save(cnn_model.state_dict(), weights_dir / "mobilenetv3_skin.pt")
    joblib.dump(
        {
            "meta_clf": meta_clf,
            "phys_scaler": phys_scaler,
            "classes": CLASSES,
            "cnn_path": str(weights_dir / "mobilenetv3_skin.pt"),
        },
        weights_dir / "hybrid_skin_model.joblib",
    )
    print("[OK] Da luu trong so chong ro ri du lieu tai ai_engine/weights/")


if __name__ == "__main__":
    main()