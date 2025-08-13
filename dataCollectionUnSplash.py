import pandas as pd
import requests
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from urllib.parse import urlparse

# Base directory
BASE_DIR = "/content/drive/MyDrive/fakeImageDetect"

def log_progress(message):
    """Log progress to file and console"""
    print(message)
    os.makedirs(f"{BASE_DIR}/logs", exist_ok=True)
    with open(f"{BASE_DIR}/logs/unsplash_download_log.txt", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - {message}\n")

def download_single_image(row, download_dir, max_retries=3):
    """Download a single image with retry logic"""
    photo_id = row['photo_id']

    # Try different URL columns that might exist
    possible_url_columns = ['photo_image_url', 'download_url', 'raw_url', 'full_url', 'regular_url', 'small_url']
    download_url = None

    for col in possible_url_columns:
        if col in row and pd.notna(row[col]) and row[col]:
            download_url = row[col]
            break

    if not download_url:
        return f"❌ No valid URL found for photo {photo_id}"

    # Create filename
    filename = f"{download_dir}/unsplash_{photo_id}.jpg"

    # Skip if already exists
    if os.path.exists(filename):
        return f"⏭️ Already exists: {photo_id}"

    # Download with retries
    for attempt in range(max_retries):
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }

            response = requests.get(download_url, headers=headers, timeout=30, stream=True)

            if response.status_code == 200:
                # Check if it's actually an image
                content_type = response.headers.get('content-type', '').lower()
                if 'image' not in content_type:
                    return f"❌ Not an image: {photo_id} (got {content_type})"

                # Download and save
                with open(filename, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)

                # Verify file size
                file_size = os.path.getsize(filename)
                if file_size < 1000:  # Less than 1KB is probably an error
                    os.remove(filename)
                    return f"❌ File too small: {photo_id} ({file_size} bytes)"

                return f"✅ Downloaded: {photo_id} ({file_size//1024}KB)"

            elif response.status_code == 403:
                return f"❌ Access denied: {photo_id}"
            elif response.status_code == 404:
                return f"❌ Not found: {photo_id}"
            else:
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                    continue
                return f"❌ HTTP {response.status_code}: {photo_id}"

        except requests.exceptions.RequestException as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            return f"❌ Network error: {photo_id} - {str(e)}"
        except Exception as e:
            return f"❌ Error: {photo_id} - {str(e)}"

    return f"❌ Failed after {max_retries} attempts: {photo_id}"

def download_unsplash_images_from_csv(max_images=5000, max_workers=10):
    """Download Unsplash images using the CSV metadata"""

    # Updated path to your uploaded folder
    csv_path = f"{BASE_DIR}/unsplash-research-dataset-lite-latest/photos.csv000"
    download_dir = f"{BASE_DIR}/dataset/real/unsplash_dataset"

    # Create download directory
    os.makedirs(download_dir, exist_ok=True)

    log_progress("📊 Reading Unsplash metadata CSV...")
    log_progress(f"📁 CSV path: {csv_path}")
    log_progress(f"💾 Download directory: {download_dir}")

    try:
        # Check if the CSV file exists
        if not os.path.exists(csv_path):
            log_progress(f"❌ CSV file not found: {csv_path}")

            # Try alternative paths
            alternative_paths = [
                f"{BASE_DIR}/unsplash-research-dataset-lite-latest/photos.csv000",
                f"{BASE_DIR}/photos.csv000",
                f"{BASE_DIR}/dataset/real/unsplash_dataset/photos.csv000"
            ]

            for alt_path in alternative_paths:
                if os.path.exists(alt_path):
                    csv_path = alt_path
                    log_progress(f"✅ Found CSV at: {csv_path}")
                    break
            else:
                log_progress("❌ Could not find photos.csv000 file")
                log_progress("💡 Please make sure the unsplash-research-dataset-lite-latest folder is uploaded correctly")
                return 0

        # Read the CSV file with correct tab separator
        log_progress("📖 Loading CSV file...")

        # The file uses TAB separators, not commas!
        try:
            log_progress("🔍 Using tab separator (detected from file inspection)")
            df = pd.read_csv(csv_path, sep='\t', on_bad_lines='skip')
            log_progress(f"✅ Successfully loaded CSV with {len(df)} photo records")

        except Exception as e:
            log_progress(f"❌ Tab separator failed: {e}")

            # Fallback strategies for problematic lines
            try:
                log_progress("🔄 Trying with error handling...")
                df = pd.read_csv(csv_path, sep='\t', on_bad_lines='skip',
                               encoding='utf-8', quoting=3)  # QUOTE_NONE
                log_progress(f"✅ Fallback successful! Loaded {len(df)} photo records")

            except Exception as e2:
                log_progress(f"❌ All strategies failed: {e2}")
                return 0
        log_progress(f"✅ Loaded CSV with {len(df)} photo records")

        # Show column names to understand the structure
        log_progress(f"📋 CSV columns: {list(df.columns)}")

        # Show first few rows to understand the data
        log_progress("📋 Sample data (first 3 rows):")
        for i in range(min(3, len(df))):
            row_info = f"Row {i+1}: "
            if 'photo_id' in df.columns:
                row_info += f"photo_id={df.iloc[i].get('photo_id', 'N/A')}"

            # Look for URL columns
            url_found = False
            for url_col in ['photo_image_url', 'download_url', 'raw_url', 'full_url']:
                if url_col in df.columns and pd.notna(df.iloc[i].get(url_col)):
                    url = str(df.iloc[i].get(url_col, 'N/A'))
                    row_info += f", {url_col}={url[:50]}..." if len(url) > 50 else f", {url_col}={url}"
                    url_found = True
                    break

            if not url_found:
                row_info += ", No URL found"

            log_progress(row_info)

        # Check if we have valid URL columns
        url_columns = ['photo_image_url', 'download_url', 'raw_url', 'full_url', 'regular_url', 'small_url']
        available_url_columns = [col for col in url_columns if col in df.columns]

        if not available_url_columns:
            log_progress(f"❌ No URL columns found! Available columns: {list(df.columns)}")
            return 0

        log_progress(f"✅ Found URL columns: {available_url_columns}")

        # Limit to requested number of images
        original_count = len(df)
        if max_images and len(df) > max_images:
            df = df.head(max_images)
            log_progress(f"📊 Limited to first {max_images} images (out of {original_count} total)")

        log_progress(f"🚀 Starting download of {len(df)} images with {max_workers} workers...")
        log_progress(f"💾 Images will be saved to: {download_dir}")

        downloaded_count = 0
        failed_count = 0
        skipped_count = 0

        # Download images in parallel
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all download tasks
            future_to_row = {
                executor.submit(download_single_image, row, download_dir): i
                for i, row in df.iterrows()
            }

            # Process completed downloads
            for future in as_completed(future_to_row):
                row_index = future_to_row[future]
                try:
                    result = future.result()

                    if result.startswith("✅"):
                        downloaded_count += 1
                    elif result.startswith("⏭️"):
                        skipped_count += 1
                    else:
                        failed_count += 1

                    # Log every 100 downloads
                    total_processed = downloaded_count + failed_count + skipped_count
                    if total_processed % 100 == 0:
                        log_progress(f"📊 Progress: {downloaded_count} downloaded, {skipped_count} skipped, {failed_count} failed")

                    # Log successful downloads every 50, and all failures
                    if (downloaded_count % 50 == 0 and result.startswith("✅")) or result.startswith("❌"):
                        log_progress(result)

                except Exception as e:
                    log_progress(f"❌ Task error for row {row_index}: {e}")
                    failed_count += 1

        log_progress(f"🎉 Download complete!")
        log_progress(f"📊 Final stats:")
        log_progress(f"   ✅ Downloaded: {downloaded_count}")
        log_progress(f"   ⏭️ Skipped (already existed): {skipped_count}")
        log_progress(f"   ❌ Failed: {failed_count}")
        log_progress(f"   📊 Success rate: {downloaded_count/(downloaded_count+failed_count)*100:.1f}%")
        log_progress(f"💾 Images saved to: {download_dir}")

        return downloaded_count

    except FileNotFoundError:
        log_progress(f"❌ CSV file not found: {csv_path}")
        log_progress("💡 Make sure you've uploaded the unsplash-research-dataset-lite-latest folder correctly")
        return 0
    except Exception as e:
        log_progress(f"❌ Error reading CSV: {e}")
        return 0

def quick_csv_preview():
    """Preview the CSV structure without downloading"""
    csv_path = f"{BASE_DIR}/unsplash-research-dataset-lite-latest/photos.csv000"

    log_progress(f"🔍 Looking for CSV at: {csv_path}")

    # Check if file exists, try alternatives if not
    if not os.path.exists(csv_path):
        alternative_paths = [
            f"{BASE_DIR}/unsplash-research-dataset-lite-latest/photos.csv000",
            f"{BASE_DIR}/photos.csv000",
            f"{BASE_DIR}/dataset/real/unsplash_dataset/photos.csv000"
        ]

        for alt_path in alternative_paths:
            if os.path.exists(alt_path):
                csv_path = alt_path
                log_progress(f"✅ Found CSV at: {csv_path}")
                break
        else:
            log_progress("❌ Could not find photos.csv000 file in any expected location")
            log_progress("📁 Please check that the unsplash-research-dataset-lite-latest folder is uploaded")
            return False

    try:
        # Read with tab separator (we know this from the inspection)
        df = pd.read_csv(csv_path, sep='\t', nrows=5, on_bad_lines='skip')

        print("📋 CSV Structure Preview:")
        print(f"Total columns: {len(df.columns)}")
        print(f"Columns: {list(df.columns)}")
        print("\n📊 Sample data:")
        print(df.to_string())

        # Check for URL columns
        url_columns = ['photo_image_url', 'download_url', 'raw_url', 'full_url', 'regular_url', 'small_url']
        available_url_columns = [col for col in url_columns if col in df.columns]
        print(f"\n🔗 Available URL columns: {available_url_columns}")

        # Get total row count
        full_df = pd.read_csv(csv_path, sep='\t', on_bad_lines='skip')
        print(f"📊 Total photos in dataset: {len(full_df):,}")

        return True
    except Exception as e:
        log_progress(f"❌ Error reading CSV: {e}")
        return False

if __name__ == "__main__":
    print("🖼️ Unsplash Image Downloader")
    print("📁 Source: unsplash-research-dataset-lite-latest folder")
    print("💾 Destination: dataset/real/unsplash_dataset")
    print("=" * 60)

    print("1. Preview CSV structure")
    print("2. Download 1,000 images (fast test)")
    print("3. Download 5,000 images (recommended)")
    print("4. Download 10,000 images (large dataset)")
    print("5. Download ALL images (might take hours)")

    choice = input("\nEnter your choice (1-5): ")

    if choice == "1":
        quick_csv_preview()
    elif choice == "2":
        download_unsplash_images_from_csv(max_images=1000, max_workers=8)
    elif choice == "3":
        download_unsplash_images_from_csv(max_images=5000, max_workers=10)
    elif choice == "4":
        download_unsplash_images_from_csv(max_images=10000, max_workers=12)
    elif choice == "5":
        download_unsplash_images_from_csv(max_images=None, max_workers=15)
    else:
        print("Invalid choice!")