import os
import shutil
from pathlib import Path
from tqdm import tqdm
from PIL import Image

# Configuration
BASE_DIR = "/content/drive/MyDrive/fakeImageDetect"  # Change this to your desired path

def download_dalle3_dataset(max_images=None):
    """Download DALL-E 3 style images from Hugging Face and add to fake dataset using hf_hub_download"""

    print("🎨 Downloading DALL-E 3-style images from Hugging Face...")

    try:
        from huggingface_hub import hf_hub_download, list_repo_files
        
        # Create directory for DALL-E 3 images
        dalle3_dir = f"{BASE_DIR}/dataset/fake/dalle3_style"
        os.makedirs(dalle3_dir, exist_ok=True)

        # Check existing files
        existing_files = [file for file in os.listdir(dalle3_dir) if file.lower().endswith(('.jpg', '.png', '.jpeg'))]

        if max_images is not None and len(existing_files) >= max_images:
            print(f"✅ DALL-E 3 images already downloaded: {len(existing_files)} images")
            return len(existing_files)

        print("📥 Listing dataset files from Hugging Face...")
        repo_id = "ehristoforu/dalle-3-images"
        files = list_repo_files(repo_id, repo_type="dataset")

        # Filter image files
        image_files = [f for f in files if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        total_available = len(image_files)

        print(f"📸 Total available images: {total_available}")

        if max_images is None:
            max_images = total_available

        downloaded_count = 0
        start_idx = len(existing_files)

        print(f"🔄 Starting download from image {start_idx}...")

        for i, file_path in enumerate(tqdm(image_files, desc="Downloading DALL-E 3 images")):
            if i < start_idx:
                continue  # Skip already downloaded

            if downloaded_count >= max_images:
                break

            try:
                local_path = hf_hub_download(repo_id=repo_id, filename=file_path, repo_type="dataset")

                image = Image.open(local_path)
                if image.mode != 'RGB':
                    image = image.convert('RGB')

                filename = f"dalle3_{i:06d}.jpg"
                filepath = os.path.join(dalle3_dir, filename)

                image.save(filepath, 'JPEG', quality=95)
                downloaded_count += 1

                if downloaded_count % 100 == 0:
                    print(f"📸 Downloaded {downloaded_count} DALL-E 3 images...")

            except Exception as e:
                print(f"❌ Error downloading image {i}: {e}")
                continue

        total_images = len(existing_files) + downloaded_count
        print(f"✅ DALL-E 3 dataset ready: {total_images} images in {dalle3_dir}")
        return total_images

    except ImportError:
        print("❌ Please install huggingface_hub: pip install huggingface_hub")
        return 0
    except Exception as e:
        print(f"❌ Error downloading DALL-E 3 dataset: {e}")
        return 0

def setup_kaggle_credentials():
    """Help setup Kaggle credentials"""

    print("🔑 Setting up Kaggle credentials...")
    print("=" * 50)

    print("📋 Instructions:")
    print("1. Go to https://www.kaggle.com/")
    print("2. Sign in → Account → API → 'Create New API Token'")
    print("3. Download kaggle.json file")
    print("4. Upload it to your environment or set environment variables")
    print("")
    print("For Colab:")
    print("- Upload kaggle.json to /content/")
    print("- Or set: os.environ['KAGGLE_USERNAME'] = 'your_username'")
    print("         os.environ['KAGGLE_KEY'] = 'your_api_key'")

    # Check if kaggle.json exists
    kaggle_path = "/content/kaggle.json"
    if os.path.exists(kaggle_path):
        # Setup Kaggle credentials
        os.makedirs("/root/.kaggle", exist_ok=True)
        shutil.copy(kaggle_path, "/root/.kaggle/kaggle.json")
        os.chmod("/root/.kaggle/kaggle.json", 0o600)
        print("✅ Kaggle credentials set up successfully!")
        return True
    else:
        print("❌ kaggle.json not found. Please upload it first or set environment variables.")
        return False

def download_kaggle_dataset():
    """Download Kaggle AI vs Real images dataset and integrate with existing dataset"""

    print("📦 Downloading Kaggle AI vs Real Images dataset...")

    try:
        # Install kagglehub if needed
        try:
            import kagglehub
        except ImportError:
            print("📥 Installing kagglehub...")
            os.system("pip install -q kagglehub")
            import kagglehub

        # Download the dataset
        print("🔄 Downloading from Kaggle... (this may take a few minutes)")
        path = kagglehub.dataset_download("tristanzhang32/ai-generated-images-vs-real-images")

        print(f"✅ Downloaded to: {path}")

        # Move/copy files to our dataset structure
        kaggle_base = Path(path)
        our_base = Path(f"{BASE_DIR}/dataset")

        # Create destination directories
        our_real_dir = our_base / "real" / "kaggle_real"
        our_fake_dir = our_base / "fake" / "kaggle_ai"

        our_real_dir.mkdir(parents=True, exist_ok=True)
        our_fake_dir.mkdir(parents=True, exist_ok=True)

        real_count = 0
        fake_count = 0

        print("🔍 Integrating Kaggle dataset structure...")
        print("   Structure: train/test → real/fake → images")

        # Process both train and test folders
        for split in ['train', 'test']:
            split_path = kaggle_base / split

            if split_path.exists():
                print(f"📁 Processing {split} folder...")

                # Copy real images from this split
                real_split_path = split_path / "real"
                if real_split_path.exists():
                    print(f"  📸 Found real images in {split}/real/")
                    for img_file in real_split_path.glob("*"):
                        if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp']:
                            try:
                                dest_file = our_real_dir / f"kaggle_{split}_real_{real_count:06d}{img_file.suffix}"
                                shutil.copy2(img_file, dest_file)
                                real_count += 1

                                if real_count % 1000 == 0:
                                    print(f"    📸 Copied {real_count} real images...")

                            except Exception as e:
                                continue

                # Copy fake images from this split
                fake_split_path = split_path / "fake"
                if fake_split_path.exists():
                    print(f"  🤖 Found fake images in {split}/fake/")
                    for img_file in fake_split_path.glob("*"):
                        if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp']:
                            try:
                                dest_file = our_fake_dir / f"kaggle_{split}_fake_{fake_count:06d}{img_file.suffix}"
                                shutil.copy2(img_file, dest_file)
                                fake_count += 1

                                if fake_count % 1000 == 0:
                                    print(f"    🤖 Copied {fake_count} fake images...")

                            except Exception as e:
                                continue
            else:
                print(f"⚠️ {split} folder not found, skipping...")

        print(f"✅ Kaggle dataset integration complete!")
        print(f"  📸 Real images added: {real_count:,}")
        print(f"  🤖 Fake images added: {fake_count:,}")
        print(f"  📁 Real images saved to: {our_real_dir}")
        print(f"  📁 Fake images saved to: {our_fake_dir}")

        return real_count, fake_count

    except Exception as e:
        print(f"❌ Error downloading Kaggle dataset: {e}")
        print("💡 Make sure you have Kaggle API credentials set up")
        print("   1. Go to kaggle.com → Account → API → Create New API Token")
        print("   2. Upload kaggle.json to your environment or set environment variables")
        return 0, 0

def download_huggingface_datasets(max_images_each=1000):
    """Download additional AI-generated datasets from Hugging Face"""

    print("🎨 Downloading additional AI-generated datasets from Hugging Face...")

    try:
        from datasets import load_dataset
    except ImportError:
        print("📥 Installing datasets...")
        os.system("pip install -q datasets")
        from datasets import load_dataset

    datasets_info = [
        {
            'name': 'poloclub/diffusiondb',
            'folder': 'diffusiondb',
            'description': 'DiffusionDB - Various AI art images',
            'image_key': 'image'
        }
    ]

    total_downloaded = 0

    for dataset_info in datasets_info:
        try:
            dataset_dir = f"{BASE_DIR}/dataset/fake/{dataset_info['folder']}"
            os.makedirs(dataset_dir, exist_ok=True)

            # Check if already downloaded
            existing_files = [f for f in os.listdir(dataset_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
            if len(existing_files) >= max_images_each:
                print(f"✅ {dataset_info['description']} already downloaded: {len(existing_files)} images")
                total_downloaded += len(existing_files)
                continue

            print(f"📥 Loading {dataset_info['description']}...")
            
            # Load dataset with streaming for large datasets
            dataset = load_dataset(dataset_info['name'], streaming=True, split="train")

            downloaded_count = 0
            start_idx = len(existing_files)

            print(f"🔄 Starting download from image {start_idx}...")

            for i, example in enumerate(tqdm(dataset, desc=f"Downloading {dataset_info['folder']}")):
                if i < start_idx:
                    continue

                if downloaded_count >= max_images_each:
                    break

                try:
                    image = example[dataset_info['image_key']]  # PIL Image
                    
                    if image.mode != 'RGB':
                        image = image.convert('RGB')

                    # Save image
                    filename = f"{dataset_info['folder']}_{i:06d}.jpg"
                    filepath = os.path.join(dataset_dir, filename)
                    image.save(filepath, 'JPEG', quality=95)

                    downloaded_count += 1

                    if downloaded_count % 100 == 0:
                        print(f"📸 Downloaded {downloaded_count} images from {dataset_info['folder']}...")

                except Exception as e:
                    print(f"❌ Error downloading image {i}: {e}")
                    continue

            dataset_total = len(existing_files) + downloaded_count
            total_downloaded += dataset_total
            print(f"✅ {dataset_info['description']}: {dataset_total} images")

        except Exception as e:
            print(f"❌ Error downloading {dataset_info['name']}: {e}")
            continue

    return total_downloaded

def check_existing_datasets():
    """Check what datasets are already available"""

    print("🔍 Checking existing datasets...")

    base_dir = Path(f"{BASE_DIR}/dataset")

    # Check real images
    real_dir = base_dir / "real"
    real_counts = {}
    total_real = 0

    if real_dir.exists():
        # Original real images (not in subfolders)
        original_real = len([f for f in real_dir.glob("*") if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp']])
        if original_real > 0:
            real_counts['original'] = original_real
            total_real += original_real

        # Kaggle real images
        kaggle_real_dir = real_dir / "kaggle_real"
        if kaggle_real_dir.exists():
            kaggle_real = len(list(kaggle_real_dir.glob("*")))
            if kaggle_real > 0:
                real_counts['kaggle'] = kaggle_real
                total_real += kaggle_real

    # Check fake images
    fake_dir = base_dir / "fake"
    fake_counts = {}
    total_fake = 0

    if fake_dir.exists():
        # Original fake images (not in subfolders)
        original_fake = len([f for f in fake_dir.glob("*") if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp']])
        if original_fake > 0:
            fake_counts['original'] = original_fake
            total_fake += original_fake

        # DALL-E 3 images
        dalle3_dir = fake_dir / "dalle3_style"
        if dalle3_dir.exists():
            dalle3_count = len(list(dalle3_dir.glob("*")))
            if dalle3_count > 0:
                fake_counts['dalle3'] = dalle3_count
                total_fake += dalle3_count

        # Kaggle AI images
        kaggle_ai_dir = fake_dir / "kaggle_ai"
        if kaggle_ai_dir.exists():
            kaggle_ai = len(list(kaggle_ai_dir.glob("*")))
            if kaggle_ai > 0:
                fake_counts['kaggle_ai'] = kaggle_ai
                total_fake += kaggle_ai

        # DiffusionDB images
        diffusiondb_dir = fake_dir / "diffusiondb"
        if diffusiondb_dir.exists():
            diffusiondb_count = len(list(diffusiondb_dir.glob("*")))
            if diffusiondb_count > 0:
                fake_counts['diffusiondb'] = diffusiondb_count
                total_fake += diffusiondb_count

    # Display results
    print(f"\n📊 Current Dataset Status:")
    print(f"  📸 Real Images: {total_real:,} total")
    for source, count in real_counts.items():
        print(f"    └── {source}: {count:,}")

    print(f"  🤖 Fake Images: {total_fake:,} total")
    for source, count in fake_counts.items():
        print(f"    └── {source}: {count:,}")

    print(f"  🎯 Grand Total: {total_real + total_fake:,} images")

    if total_real + total_fake > 0:
        real_pct = total_real/(total_real + total_fake)*100
        fake_pct = total_fake/(total_real + total_fake)*100
        print(f"  📈 Balance: {real_pct:.1f}% real, {fake_pct:.1f}% fake")

    return {
        'real_counts': real_counts,
        'fake_counts': fake_counts,
        'total_real': total_real,
        'total_fake': total_fake
    }

def setup_enhanced_dataset(max_dalle3_images=3000, max_diffusion_images=1000):
    """Setup enhanced dataset with modern AI-generated images"""

    print("🚀 Setting up enhanced fake image dataset...")
    print("=" * 50)

    # Create base directories
    os.makedirs(f"{BASE_DIR}/dataset/fake", exist_ok=True)
    os.makedirs(f"{BASE_DIR}/dataset/real", exist_ok=True)

    # Check current status
    print("📊 Checking current dataset status...")
    current_status = check_existing_datasets()

    # Download DALL-E 3 style images
    print("\n" + "="*50)
    dalle3_count = download_dalle3_dataset(max_images=max_dalle3_images)

    # Download Kaggle dataset
    print("\n" + "="*50)
    kaggle_real, kaggle_fake = download_kaggle_dataset()

    # Download additional HuggingFace datasets
    print("\n" + "="*50)
    hf_count = download_huggingface_datasets(max_images_each=max_diffusion_images)

    # Final status check
    print("\n" + "="*50)
    final_status = check_existing_datasets()

    print(f"\n🎉 Enhanced Dataset Setup Complete!")
    print(f"📈 Dataset Growth Summary:")
    print(f"  📸 Real images: {current_status['total_real']:,} → {final_status['total_real']:,} (+{final_status['total_real'] - current_status['total_real']:,})")
    print(f"  🤖 Fake images: {current_status['total_fake']:,} → {final_status['total_fake']:,} (+{final_status['total_fake'] - current_status['total_fake']:,})")
    print(f"  🎯 Total: {current_status['total_real'] + current_status['total_fake']:,} → {final_status['total_real'] + final_status['total_fake']:,} (+{(final_status['total_real'] + final_status['total_fake']) - (current_status['total_real'] + current_status['total_fake']):,})")

    return final_status

def install_required_packages():
    """Install required packages for dataset download"""
    
    print("📦 Installing required packages...")
    
    packages = [
        "huggingface_hub",
        "datasets", 
        "kagglehub",
        "Pillow",
        "tqdm"
    ]
    
    for package in packages:
        try:
            __import__(package.replace("-", "_"))
            print(f"✅ {package} already installed")
        except ImportError:
            print(f"📥 Installing {package}...")
            os.system(f"pip install -q {package}")

def main():
    """Main function to run dataset setup"""
    
    print("🤖 Fake Image Detection Dataset Setup")
    print("=" * 60)
    
    print(f"📁 Base Directory: {BASE_DIR}")
    print(f"📊 Dataset will be saved to: {BASE_DIR}/dataset/")
    
    # Install packages
    install_required_packages()
    
    print("\nDataset Setup Options:")
    print("1. Check existing datasets")
    print("2. Setup Kaggle credentials")
    print("3. Download DALL-E 3 images only")
    print("4. Download Kaggle dataset only") 
    print("5. Download HuggingFace datasets only")
    print("6. Complete enhanced dataset setup (All sources)")
    print("7. Custom setup")
    
    choice = input("\nEnter your choice (1-7): ").strip()
    
    if choice == "1":
        check_existing_datasets()
        
    elif choice == "2":
        setup_kaggle_credentials()
        
    elif choice == "3":
        max_images = input("Enter max DALL-E 3 images to download (default: 3000): ").strip()
        max_images = int(max_images) if max_images.isdigit() else 3000
        download_dalle3_dataset(max_images=max_images)
        
    elif choice == "4":
        print("Setting up Kaggle credentials first...")
        if setup_kaggle_credentials():
            download_kaggle_dataset()
        else:
            print("❌ Please setup Kaggle credentials first")
            
    elif choice == "5":
        max_images = input("Enter max images per HF dataset (default: 1000): ").strip()
        max_images = int(max_images) if max_images.isdigit() else 1000
        download_huggingface_datasets(max_images_each=max_images)
        
    elif choice == "6":
        max_dalle3 = input("Enter max DALL-E 3 images (default: 3000): ").strip()
        max_dalle3 = int(max_dalle3) if max_dalle3.isdigit() else 3000
        
        max_diffusion = input("Enter max DiffusionDB images (default: 1000): ").strip() 
        max_diffusion = int(max_diffusion) if max_diffusion.isdigit() else 1000
        
        setup_enhanced_dataset(max_dalle3_images=max_dalle3, max_diffusion_images=max_diffusion)
        
    elif choice == "7":
        print("🛠️ Custom Setup")
        print("Available functions:")
        print("  - check_existing_datasets()")
        print("  - setup_kaggle_credentials()")
        print("  - download_dalle3_dataset(max_images=3000)")
        print("  - download_kaggle_dataset()")
        print("  - download_huggingface_datasets(max_images_each=1000)")
        print("  - setup_enhanced_dataset(max_dalle3_images=3000, max_diffusion_images=1000)")
        
    else:
        print("❌ Invalid choice! Please select 1-7")

if __name__ == "__main__":
    main()