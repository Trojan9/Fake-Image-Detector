import requests
import os
import time
import zipfile
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor
import json

# Base directory - will be created if doesn't exist
BASE_DIR = "/content/drive/MyDrive/fakeImageDetect"

def setup_directories():
    """Create the main directory structure"""
    dirs = [
        f"{BASE_DIR}/dataset/real/unsplash_dataset",
        f"{BASE_DIR}/dataset/real/pexels",
        f"{BASE_DIR}/dataset/real/coco",
        f"{BASE_DIR}/dataset/real/imagenet_subset",
        f"{BASE_DIR}/dataset/fake/thisperson",
        f"{BASE_DIR}/dataset/fake/stable_diffusion",
        f"{BASE_DIR}/dataset/fake/reddit_stablediffusion",
        f"{BASE_DIR}/dataset/fake/reddit_aiart",
        f"{BASE_DIR}/dataset/fake/huggingface_generated",
        f"{BASE_DIR}/logs"
    ]

    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"Created directory: {dir_path}")

def log_progress(message):
    """Log progress to file and console"""
    print(message)
    # Ensure logs directory exists before writing
    os.makedirs(f"{BASE_DIR}/logs", exist_ok=True)
    with open(f"{BASE_DIR}/logs/collection_log.txt", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - {message}\n")

# 🟢 REAL IMAGES

def download_unsplash_images(query, count=1000):
    """Download real images from Unsplash"""
    UNSPLASH_ACCESS_KEY = "YOUR_UNSPLASH_ACCESS_KEY_HERE"  # Get from https://unsplash.com/developers

    url = "https://api.unsplash.com/search/photos"
    headers = {"Authorization": f"Client-ID {UNSPLASH_ACCESS_KEY}"}

    downloaded = 0

    for page in range(1, (count//30) + 1):
        if downloaded >= count:
            break

        params = {
            "query": query,
            "page": page,
            "per_page": 30,
            "orientation": "all"
        }

        try:
            response = requests.get(url, headers=headers, params=params)
            data = response.json()

            if "results" not in data:
                log_progress(f"No results for query: {query}, page: {page}")
                continue

            for i, photo in enumerate(data["results"]):
                if downloaded >= count:
                    break

                img_url = photo["urls"]["regular"]
                img_response = requests.get(img_url, timeout=10)

                filename = f"{BASE_DIR}/dataset/real/unsplash/{query}_{page}_{i}.jpg"
                with open(filename, "wb") as f:
                    f.write(img_response.content)

                downloaded += 1
                log_progress(f"Downloaded Unsplash: {filename} ({downloaded}/{count})")

                time.sleep(0.1)  # Rate limiting

        except Exception as e:
            log_progress(f"Error downloading from Unsplash: {e}")
            continue

def download_pexels_images(query, count=1000):
    """Download real images from Pexels"""
    PEXELS_API_KEY = "YOUR_PEXELS_API_KEY_HERE"  # Get from https://www.pexels.com/api/

    url = "https://api.pexels.com/v1/search"
    headers = {"Authorization": PEXELS_API_KEY}

    downloaded = 0

    for page in range(1, (count//80) + 1):
        if downloaded >= count:
            break

        params = {
            "query": query,
            "page": page,
            "per_page": 80
        }

        try:
            response = requests.get(url, headers=headers, params=params)
            data = response.json()

            if "photos" not in data:
                log_progress(f"No photos for query: {query}, page: {page}")
                continue

            for i, photo in enumerate(data["photos"]):
                if downloaded >= count:
                    break

                img_url = photo["src"]["large"]
                img_response = requests.get(img_url, timeout=10)

                filename = f"{BASE_DIR}/dataset/real/pexels/{query}_{page}_{i}.jpg"
                with open(filename, "wb") as f:
                    f.write(img_response.content)

                downloaded += 1
                log_progress(f"Downloaded Pexels: {filename} ({downloaded}/{count})")

                time.sleep(0.5)  # Pexels rate limiting

        except Exception as e:
            log_progress(f"Error downloading from Pexels: {e}")
            continue

def download_unsplash_dataset():
    """Download the Unsplash Lite dataset (25K images, ~1GB)"""
    # Only offering the lite version - 500GB is unrealistic for most people!
    dataset_url = "https://unsplash.com/data/lite/latest"

    print("\n📸 Unsplash Lite Dataset:")
    print("- ~25,000 high-quality images")
    print("- ~1GB download size")
    print("- Professional photography")

    confirm = input("Download Unsplash Lite dataset? (y/n): ")
    if confirm.lower() != 'y':
        log_progress("Unsplash dataset download skipped")
        return

    zip_path = f"{BASE_DIR}/unsplash_lite.zip"

    log_progress("Starting Unsplash Lite dataset download (~1GB)...")

    try:
        response = requests.get(dataset_url, stream=True)
        total_size = int(response.headers.get('content-length', 0))

        with open(zip_path, "wb") as f:
            downloaded = 0
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        if downloaded % (1024*1024*50) == 0:  # Log every 50MB
                            log_progress(f"Unsplash download: {percent:.1f}% ({downloaded//1024//1024}MB)")

        log_progress("Extracting Unsplash dataset...")
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(f"{BASE_DIR}/dataset/real/unsplash_dataset/")

        os.remove(zip_path)
        log_progress("Unsplash Lite dataset downloaded successfully! (~25K images)")

    except Exception as e:
        log_progress(f"Error downloading Unsplash dataset: {e}")

def download_coco_subset():
    """Download just a subset of COCO for space efficiency"""
    log_progress("Downloading COCO validation set (smaller than train set)...")

    # COCO val2017 is ~1GB with ~5K images - much more reasonable
    url = "http://images.cocodataset.org/zips/val2017.zip"
    zip_path = f"{BASE_DIR}/coco_val2017.zip"

    try:
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))

        with open(zip_path, "wb") as f:
            downloaded = 0
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        if downloaded % (1024*1024*20) == 0:  # Log every 20MB
                            log_progress(f"COCO download: {percent:.1f}%")

        log_progress("Extracting COCO dataset...")
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(f"{BASE_DIR}/dataset/real/coco/")

        os.remove(zip_path)
        log_progress("COCO validation set downloaded! (~5K images, ~1GB)")

    except Exception as e:
        log_progress(f"Error downloading COCO: {e}")

def download_imagenet_subset():
    """Download a subset of ImageNet validation set"""
    # Using a smaller subset for personal projects
    url = "https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_val.tar"

    log_progress("Note: ImageNet requires registration at image-net.org")
    log_progress("For this script, we'll use a public subset instead")

    # Alternative: Use a public ImageNet subset
    try:
        # This would need to be replaced with an actual accessible URL
        log_progress("ImageNet download requires manual registration - skipping")
        log_progress("Consider downloading manually from: https://image-net.org/download.php")
    except Exception as e:
        log_progress(f"Error with ImageNet: {e}")

# 🔴 FAKE IMAGES

def download_thispersondoesnotexist(count=1000):
    """Download fake faces from This Person Does Not Exist"""
    downloaded = 0

    for i in range(count):
        try:
            response = requests.get("https://thispersondoesnotexist.com/image", timeout=10)

            filename = f"{BASE_DIR}/dataset/fake/thisperson/person_{i:04d}.jpg"
            with open(filename, "wb") as f:
                f.write(response.content)

            downloaded += 1
            log_progress(f"Downloaded fake person: {filename} ({downloaded}/{count})")

            time.sleep(2)  # Be respectful with requests

        except Exception as e:
            log_progress(f"Error downloading fake person {i}: {e}")
            continue

def generate_stable_diffusion_images(count=1000):
    """Generate fake images using Stable Diffusion"""
    try:
        from diffusers import StableDiffusionPipeline
        import torch

        # Load model
        pipe = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        pipe = pipe.to(device)
        log_progress(f"Stable Diffusion loaded on {device}")

        prompts = [
            "a portrait of a person, photorealistic",
            "a landscape photograph, professional photography",
            "a city street scene, high quality photo",
            "an animal in nature, wildlife photography",
            "a food photograph, commercial photography",
            "an architectural building, architectural photography",
            "a car on a road, automotive photography",
            "a sunset over mountains, landscape photography",
            "a person walking in a park, street photography",
            "a flower garden, macro photography"
        ]

        for i in range(count):
            try:
                prompt = prompts[i % len(prompts)]

                # Generate image
                image = pipe(prompt, num_inference_steps=20, guidance_scale=7.5).images[0]

                # Save
                filename = f"{BASE_DIR}/dataset/fake/stable_diffusion/generated_{i:04d}.png"
                image.save(filename)
                log_progress(f"Generated SD image: {filename} ({i+1}/{count})")

            except Exception as e:
                log_progress(f"Error generating image {i}: {e}")
                continue

    except ImportError:
        log_progress("Stable Diffusion libraries not installed. Install with: pip install diffusers torch transformers")
    except Exception as e:
        log_progress(f"Error setting up Stable Diffusion: {e}")

def scrape_reddit_images(subreddit_name, count=1000):
    """Scrape images from Reddit AI art subreddits"""
    try:
        import praw

        # Set up Reddit API (you'll need to get credentials)
        reddit = praw.Reddit(
            client_id="YOUR_REDDIT_CLIENT_ID_HERE",
            client_secret="YOUR_REDDIT_CLIENT_SECRET_HERE",
            user_agent="fake_image_detector_v1.0"
        )

        subreddit = reddit.subreddit(subreddit_name)
        downloaded = 0

        for submission in subreddit.hot(limit=count * 3):  # Get more to filter
            if downloaded >= count:
                break

            # Check if it's an image URL
            url = submission.url
            if any(url.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png']):
                try:
                    response = requests.get(url, timeout=10)

                    # Get file extension
                    parsed_url = urlparse(url)
                    ext = os.path.splitext(parsed_url.path)[1] or '.jpg'

                    filename = f"{BASE_DIR}/dataset/fake/reddit_{subreddit_name.lower()}/{submission.id}{ext}"
                    with open(filename, "wb") as f:
                        f.write(response.content)

                    downloaded += 1
                    log_progress(f"Downloaded Reddit {subreddit_name}: {filename} ({downloaded}/{count})")

                    time.sleep(1)  # Rate limiting

                except Exception as e:
                    log_progress(f"Error downloading Reddit image {url}: {e}")
                    continue

    except ImportError:
        log_progress("PRAW not installed. Install with: pip install praw")
    except Exception as e:
        log_progress(f"Error setting up Reddit scraper: {e}")

def save_dataset_info():
    """Save information about the collected dataset"""
    info = {
        "collection_date": time.strftime('%Y-%m-%d %H:%M:%S'),
        "sources": {
            "real": ["unsplash", "pexels", "coco"],
            "fake": ["thispersondoesnotexist", "stable_diffusion", "reddit"]
        },
        "directory_structure": {
            "real_images": f"{BASE_DIR}/dataset/real/",
            "fake_images": f"{BASE_DIR}/dataset/fake/",
            "logs": f"{BASE_DIR}/logs/"
        }
    }

    with open(f"{BASE_DIR}/dataset_info.json", "w") as f:
        json.dump(info, f, indent=2)

    log_progress("Dataset info saved!")

def collect_sample_dataset():
    """Collect a space-efficient sample dataset for testing"""
    log_progress("Starting space-efficient dataset collection...")

    # Setup directories
    setup_directories()

    print("\n💾 STORAGE ESTIMATE:")
    print("- Unsplash Lite: ~1GB (25K images)")
    print("- Generated fakes: ~200MB (1K images)")
    print("- Scraped fakes: ~100MB (500 images)")
    print("- Total: ~1.5GB")

    # Collect real images
    log_progress("Collecting real images...")
    download_unsplash_dataset()  # 25K images, ~1GB

    # Skip other APIs to save space and avoid rate limits
    log_progress("Collecting fake images...")
    download_thispersondoesnotexist(500)  # Small amount
    generate_stable_diffusion_images(1000)  # Good variety

    # Save dataset info
    save_dataset_info()

    log_progress("Space-efficient dataset collection complete!")
    log_progress("Total: ~26,500 images in ~1.5GB")

def collect_full_dataset():
    """Collect a reasonable full dataset (under 10GB)"""
    log_progress("Starting full dataset collection...")

    # Setup directories
    setup_directories()

    print("\n💾 STORAGE ESTIMATE:")
    print("- Unsplash Lite: ~1GB (25K images)")
    print("- COCO subset: ~1GB (5K images)")
    print("- Pexels: ~500MB (2K images)")
    print("- Generated fakes: ~2GB (10K images)")
    print("- Scraped fakes: ~1GB (3K images)")
    print("- Total: ~5.5GB")

    confirm = input("Continue with ~5.5GB download? (y/n): ")
    if confirm.lower() != 'y':
        log_progress("Full dataset collection cancelled")
        return

    # Real images
    log_progress("Collecting real images...")
    download_unsplash_dataset()  # 25K images
    download_coco_subset()  # 5K images
    download_pexels_images("landscape", 1000)  # Smaller amount
    download_pexels_images("portrait", 1000)   # Smaller amount

    # Fake images
    log_progress("Collecting fake images...")
    download_thispersondoesnotexist(2000)  # Reasonable amount
    generate_stable_diffusion_images(8000)  # Main source of fakes
    scrape_reddit_images("StableDiffusion", 1500)  # Limited amount
    scrape_reddit_images("AIArt", 1500)     # Limited amount

    # Save dataset info
    save_dataset_info()

    log_progress("Full dataset collection complete!")
    log_progress("Total: ~45K images in ~5.5GB")

if __name__ == "__main__":
    print("Fake Image Detection Dataset Collector")
    print("=====================================")
    print("1. Collect sample dataset (fast, for testing)")
    print("2. Collect full dataset (slow, for production)")

    choice = input("Enter your choice (1 or 2): ")

    if choice == "1":
        collect_sample_dataset()
    elif choice == "2":
        collect_full_dataset()
    else:
        print("Invalid choice!")

    print(f"\nDataset saved in: {BASE_DIR}/")
    print(f"Check logs in: {BASE_DIR}/logs/collection_log.txt")