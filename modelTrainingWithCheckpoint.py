import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from PIL import Image
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
import time

# Configuration
BASE_DIR = "/content/drive/MyDrive/fakeImageDetect"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class FakeImageDataset(Dataset):
    """Custom dataset for fake image detection"""

    def __init__(self, real_dir, fake_dir, transform=None, max_samples_per_class=None):
        """
        Args:
            real_dir: Directory containing real images
            fake_dir: Directory containing fake images
            transform: Optional transform to be applied on images
            max_samples_per_class: Limit samples per class (for testing)
        """
        self.transform = transform
        self.samples = []
        self.labels = []

        # Load real images (label = 0)
        real_count = self._load_images_from_dir(real_dir, label=0, max_samples=max_samples_per_class)
        print(f"📸 Loaded {real_count:,} real images")

        # Load fake images (label = 1)
        fake_count = self._load_images_from_dir(fake_dir, label=1, max_samples=max_samples_per_class)
        print(f"🤖 Loaded {fake_count:,} fake images")

        print(f"🎯 Total dataset size: {len(self.samples):,} images")
        print(f"⚖️ Balance: {real_count:,} real / {fake_count:,} fake")

    def _load_images_from_dir(self, directory, label, max_samples=None):
        """Load image paths from directory recursively"""
        image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp'}
        count = 0

        for root, dirs, files in os.walk(directory):
            for file in files:
                if os.path.splitext(file.lower())[1] in image_extensions:
                    if max_samples and count >= max_samples:
                        return count

                    file_path = os.path.join(root, file)
                    self.samples.append(file_path)
                    self.labels.append(label)
                    count += 1

        return count

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]

        try:
            # Load and convert image
            image = Image.open(img_path).convert('RGB')

            if self.transform:
                image = self.transform(image)

            return image, label

        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a black image if loading fails
            if self.transform:
                dummy_image = self.transform(Image.new('RGB', (224, 224), color='black'))
            else:
                dummy_image = torch.zeros(3, 224, 224)
            return dummy_image, label

def get_data_transforms():
    """Define data transforms for training and validation"""

    # Training transforms (with augmentation)
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])  # ImageNet normalization
    ])

    # Validation/test transforms (no augmentation)
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform

def create_model(model_name='efficientnet_b0', num_classes=2, pretrained=True):
    """Create a model for fake image detection"""

    if model_name == 'resnet50':
        model = models.resnet50(pretrained=pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == 'efficientnet_b0':
        model = models.efficientnet_b0(pretrained=pretrained)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif model_name == 'vit_b_16':  # Vision Transformer
        model = models.vit_b_16(pretrained=pretrained)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)

    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model

def check_existing_dataset():
    """Check what datasets are already available without downloading"""

    print("🔍 Checking existing datasets...")

    real_dir = f"{BASE_DIR}/dataset/real"
    fake_dir = f"{BASE_DIR}/dataset/fake"

    total_real = 0
    total_fake = 0

    # Count real images
    if os.path.exists(real_dir):
        for root, dirs, files in os.walk(real_dir):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp')):
                    total_real += 1

    # Count fake images
    if os.path.exists(fake_dir):
        for root, dirs, files in os.walk(fake_dir):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp')):
                    total_fake += 1

    print(f"📊 Existing Dataset:")
    print(f"  📸 Real images: {total_real:,}")
    print(f"  🤖 Fake images: {total_fake:,}")
    print(f"  🎯 Total: {total_real + total_fake:,} images")

    if total_real + total_fake == 0:
        print("❌ No dataset found! Please ensure images are in:")
        print(f"   Real: {real_dir}")
        print(f"   Fake: {fake_dir}")
        return False

    return True

def prepare_datasets_no_download(test_size=0.2, val_size=0.1, max_samples_per_class=None):
    """Prepare datasets using existing downloaded images only"""

    print("📊 Preparing datasets from existing images...")

    # Check if dataset exists
    if not check_existing_dataset():
        raise ValueError("No dataset found! Please download datasets first.")

    real_dir = f"{BASE_DIR}/dataset/real"
    fake_dir = f"{BASE_DIR}/dataset/fake"

    train_transform, val_transform = get_data_transforms()

    # Create full dataset first to get splits
    print("🔍 Loading existing dataset...")
    full_dataset = FakeImageDataset(
        real_dir=real_dir,
        fake_dir=fake_dir,
        transform=None,  # We'll apply transforms later
        max_samples_per_class=max_samples_per_class
    )

    # Calculate split sizes
    dataset_size = len(full_dataset)
    test_size_abs = int(dataset_size * test_size)
    val_size_abs = int(dataset_size * val_size)
    train_size_abs = dataset_size - test_size_abs - val_size_abs

    print(f"📊 Dataset splits:")
    print(f"  🏋️ Train: {train_size_abs:,} images ({train_size_abs/dataset_size*100:.1f}%)")
    print(f"  ✅ Validation: {val_size_abs:,} images ({val_size_abs/dataset_size*100:.1f}%)")
    print(f"  🧪 Test: {test_size_abs:,} images ({test_size_abs/dataset_size*100:.1f}%)")

    # Split the dataset
    train_indices, val_indices, test_indices = random_split(
        range(dataset_size),
        [train_size_abs, val_size_abs, test_size_abs],
        generator=torch.Generator().manual_seed(42)  # For reproducibility
    )

    # Create separate datasets with appropriate transforms
    class TransformedSubset(torch.utils.data.Dataset):
        def __init__(self, base_dataset, indices, transform):
            self.base_dataset = base_dataset
            self.indices = indices
            self.transform = transform

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, idx):
            base_idx = self.indices[idx]
            img_path = self.base_dataset.samples[base_idx]
            label = self.base_dataset.labels[base_idx]

            try:
                image = Image.open(img_path).convert('RGB')
                if self.transform:
                    image = self.transform(image)
                return image, label
            except:
                # Return dummy image if loading fails
                if self.transform:
                    dummy_image = self.transform(Image.new('RGB', (224, 224), color='black'))
                else:
                    dummy_image = torch.zeros(3, 224, 224)
                return dummy_image, label

    train_dataset = TransformedSubset(full_dataset, train_indices, train_transform)
    val_dataset = TransformedSubset(full_dataset, val_indices, val_transform)
    test_dataset = TransformedSubset(full_dataset, test_indices, val_transform)

    return train_dataset, val_dataset, test_dataset

def create_data_loaders(train_dataset, val_dataset, test_dataset, batch_size=32, num_workers=4):
    """Create data loaders for training"""

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    return train_loader, val_loader, test_loader

def save_checkpoint(model, optimizer, scheduler, epoch, history, best_val_acc, model_name):
    """Save training checkpoint every epoch"""
    save_dir = f"{BASE_DIR}/checkpoints"
    os.makedirs(save_dir, exist_ok=True)

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'history': history,
        'best_val_acc': best_val_acc,
        'model_name': model_name,
        'timestamp': time.strftime("%Y%m%d_%H%M%S")
    }

    # Use display epoch number (epoch + 1) for filename
    display_epoch = epoch + 1
    checkpoint_path = f"{save_dir}/{model_name}_epoch_{display_epoch:03d}.pth"
    torch.save(checkpoint, checkpoint_path)

    # Also save as latest checkpoint
    latest_path = f"{save_dir}/{model_name}_latest.pth"
    torch.save(checkpoint, latest_path)

    print(f"💾 Checkpoint saved: {checkpoint_path}")

    # Clean up old checkpoints (keep last 5)
    cleanup_old_checkpoints(model_name, keep_last_n=5)

    return checkpoint_path

def cleanup_old_checkpoints(model_name, keep_last_n=5):
    """Clean up old checkpoints to save disk space"""
    checkpoint_dir = f"{BASE_DIR}/checkpoints"
    if not os.path.exists(checkpoint_dir):
        return

    # Find all checkpoint files for this model
    checkpoint_files = []
    for file in os.listdir(checkpoint_dir):
        if file.startswith(f"{model_name}_epoch_") and file.endswith('.pth'):
            try:
                epoch_num = int(file.split('_epoch_')[1].split('.')[0])
                filepath = os.path.join(checkpoint_dir, file)
                checkpoint_files.append((epoch_num, filepath))
            except:
                continue

    # Sort by epoch number and keep only the last N
    checkpoint_files.sort(key=lambda x: x[0])

    if len(checkpoint_files) > keep_last_n:
        files_to_delete = checkpoint_files[:-keep_last_n]
        for epoch_num, filepath in files_to_delete:
            try:
                os.remove(filepath)
                print(f"🗑️ Deleted old checkpoint: epoch {epoch_num}")
            except:
                continue

def load_checkpoint(checkpoint_path, model, optimizer, scheduler):
    """Load training checkpoint"""
    print(f"📂 Loading checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    start_epoch = checkpoint['epoch'] + 1
    history = checkpoint['history']
    best_val_acc = checkpoint['best_val_acc']

    print(f"✅ Resuming from epoch {start_epoch + 1} (best val acc: {best_val_acc:.2f}%)")

    return start_epoch, history, best_val_acc

def find_latest_checkpoint(model_name):
    """Find the latest checkpoint for a model"""
    checkpoint_dir = f"{BASE_DIR}/checkpoints"
    latest_path = f"{checkpoint_dir}/{model_name}_latest.pth"

    if os.path.exists(latest_path):
        return latest_path
    return None

def train_model(model, train_loader, val_loader, num_epochs=15, learning_rate=0.001,
                model_name='efficientnet_b0', resume_from_checkpoint=None):
    """Train the model with checkpoint saving every epoch"""

    print(f"🚀 Training {model_name} on {DEVICE}")
    print(f"⏱️ Epochs: {num_epochs}")
    print(f"📈 Learning Rate: {learning_rate}")
    print(f"💾 Saving checkpoint every epoch")

    # Move model to device
    model = model.to(DEVICE)

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # Initialize training variables
    start_epoch = 0
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    best_val_acc = 0.0

    # Load checkpoint if specified
    if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
        start_epoch, history, best_val_acc = load_checkpoint(
            resume_from_checkpoint, model, optimizer, scheduler
        )

    # Training loop
    for epoch in range(start_epoch, num_epochs):
        epoch_start_time = time.time()
        print(f"\n📈 Epoch {epoch+1}/{num_epochs}")
        print("-" * 50)

        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        train_pbar = tqdm(train_loader, desc="Training")
        for batch_idx, (images, labels) in enumerate(train_pbar):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            # Forward pass
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward pass
            loss.backward()
            optimizer.step()

            # Statistics
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

            # Update progress bar
            train_pbar.set_postfix({
                'Loss': f"{loss.item():.4f}",
                'Acc': f"{100*train_correct/train_total:.2f}%"
            })

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc="Validation")
            for images, labels in val_pbar:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

                val_pbar.set_postfix({
                    'Loss': f"{loss.item():.4f}",
                    'Acc': f"{100*val_correct/val_total:.2f}%"
                })

        # Calculate averages
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        train_acc = 100 * train_correct / train_total
        val_acc = 100 * val_correct / val_total

        # Save history
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)

        # Update best validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            print(f"🎯 New best validation accuracy: {best_val_acc:.2f}%")

        # Update learning rate
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        # Calculate epoch time
        epoch_time = time.time() - epoch_start_time

        # Print epoch results
        print(f"📊 Results - Train: {train_acc:.2f}% | Val: {val_acc:.2f}% | Time: {epoch_time/60:.1f}min | LR: {current_lr:.6f}")

        # Save checkpoint every epoch
        save_checkpoint(model, optimizer, scheduler, epoch, history, best_val_acc, model_name)

        # Estimate remaining time
        remaining_epochs = num_epochs - (epoch + 1)
        estimated_remaining = (remaining_epochs * epoch_time) / 60
        if remaining_epochs > 0:
            print(f"⏱️ Estimated remaining time: {estimated_remaining:.1f} minutes")

    print(f"\n🎉 Training completed! Best validation accuracy: {best_val_acc:.2f}%")
    return model, history

def evaluate_model(model, test_loader):
    """Evaluate the model on test set"""
    print("🧪 Evaluating model...")

    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_predictions, average='binary')

    print(f"📊 Test Results:")
    print(f"  🎯 Accuracy: {accuracy*100:.2f}%")
    print(f"  📈 Precision: {precision:.4f}")
    print(f"  📉 Recall: {recall:.4f}")
    print(f"  🔄 F1-Score: {f1:.4f}")

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def train_from_existing_dataset(model_name='efficientnet_b0', num_epochs=15, resume=True):
    """Complete training pipeline using existing dataset"""
    print(f"🚀 Training {model_name} from existing dataset")

    # Check for existing checkpoint if resume is enabled
    latest_checkpoint = None
    if resume:
        latest_checkpoint = find_latest_checkpoint(model_name)
        if latest_checkpoint:
            print(f"📂 Found checkpoint: {latest_checkpoint}")
            user_input = input("Resume training? (y/n): ").lower().strip()
            if user_input != 'y':
                latest_checkpoint = None

    # Prepare datasets (no downloads)
    train_dataset, val_dataset, test_dataset = prepare_datasets_no_download()

    # Create data loaders
    batch_size = 24 if model_name == 'resnet50' else 32
    train_loader, val_loader, test_loader = create_data_loaders(
        train_dataset, val_dataset, test_dataset,
        batch_size=batch_size,
        num_workers=4
    )

    # Create model
    model = create_model(model_name, num_classes=2, pretrained=True)

    # Model-specific learning rate
    learning_rate = 0.0005 if model_name == 'resnet50' else 0.001

    # Train model
    trained_model, history = train_model(
        model, train_loader, val_loader,
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        model_name=model_name,
        resume_from_checkpoint=latest_checkpoint
    )

    # Evaluate model
    metrics = evaluate_model(trained_model, test_loader)

    # Save final model
    save_dir = f"{BASE_DIR}/models"
    os.makedirs(save_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    final_model_path = f"{save_dir}/{model_name}_final_{timestamp}.pth"
    torch.save(trained_model.state_dict(), final_model_path)
    print(f"💾 Final model saved: {final_model_path}")

    return trained_model, metrics, history

if __name__ == "__main__":
    print("🤖 Fake Image Detection Training (No Downloads)")
    print("=" * 50)
    print(f"💻 Device: {DEVICE}")

    print("\nOptions:")
    print("1. Train EfficientNet-B0")
    print("2. Train ResNet50")
    print("3. Train Vision Transformer")
    print("4. Check existing dataset")
    print("5. Resume specific model")

    choice = input("\nEnter choice (1-5): ")

    if choice == "1":
        train_from_existing_dataset('efficientnet_b0')
    elif choice == "2":
        train_from_existing_dataset('resnet50')
    elif choice == "3":
        train_from_existing_dataset('vit_b_16')
    elif choice == "4":
        check_existing_dataset()
    elif choice == "5":
        model_name = input("Enter model name (efficientnet_b0/resnet50/vit_b_16): ")
        train_from_existing_dataset(model_name)
    else:
        print("❌ Invalid choice!")

    # Quick usage examples:
    print("\n📝 Quick Usage:")
    print("# Train EfficientNet-B0 from existing dataset:")
    print("train_from_existing_dataset('efficientnet_b0', num_epochs=20)")
    print("\n# Train ResNet50:")
    print("train_from_existing_dataset('resnet50', num_epochs=15)")
    print("\n# Check what's in your dataset:")
    print("check_existing_dataset()")