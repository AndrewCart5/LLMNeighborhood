import os
import time
import csv
import io
import base64
import pandas as pd
import anthropic
from PIL import Image
from google.colab import userdata

# ============================================================
# CONFIGURATION
# ============================================================

MODEL = "claude-opus-4-7"

# Initialize Anthropic client from Colab Secrets
client = anthropic.Anthropic(api_key=userdata.get('Opus_Secret'))

# Prompt
prompt = (
    "Is the road shown in the image a multi-lane road (more than one lane per direction)? "
    "Please answer only with 'Yes' or 'No'. and Is the road in the image a single-lane road "
    "(one lane per direction)? Please answer only with 'Yes' or 'No'. and Is there a sidewalk "
    "visible in the image? Respond only with 'Yes' or 'No'. and Is there a streetlight "
    "visible in the image? Respond only with 'Yes' or 'No'. and Is there a powerline "
    "visible in the image? Please respond with 'Yes' or 'No'. and Is there an apartment "
    "visible in the image? Respond only with 'Yes' or 'No'. Respond in this format: "
    "yes, no, no, yes, no, no"
)

# Folder and Excel Paths
folder_path = '/content/drive/MyDrive/GSV Microscope/YOLOV92/YOLOV9/data/Validation/ALL'
excel_path = '/content/FileNames.xlsx'

# Supported image formats for Claude
SUPPORTED_MEDIA_TYPES = {
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.png': 'image/png',
    '.webp': 'image/webp',
    '.gif': 'image/gif',
    '.bmp': 'image/bmp'
}

results = []

# ============================================================
# IMAGE LOADER
# ============================================================

def load_image_for_claude(img_path: str):
    """Return (media_type, base64_data) for a local image.
    Unsupported formats (e.g. BMP) are converted to PNG in memory."""
    ext = os.path.splitext(img_path)[1].lower()
    media_type = SUPPORTED_MEDIA_TYPES.get(ext)

    if media_type is None or ext == '.bmp':
        buf = io.BytesIO()
        Image.open(img_path).convert('RGB').save(buf, format='PNG')
        raw = buf.getvalue()
        media_type = 'image/png'
    else:
        with open(img_path, 'rb') as f:
            raw = f.read()

    return media_type, base64.standard_b64encode(raw).decode('utf-8')

# ============================================================
# MAIN RUNNER FOR ALL IMAGES IN EXCEL
# ============================================================

if not os.path.exists(folder_path):
    print(f"Folder path '{folder_path}' does not exist. Please check your Drive setup.")
elif not os.path.exists(excel_path):
    print(f"Excel file '{excel_path}' does not exist. Please ensure it is uploaded.")
else:
    try:
        # Read the Excel file
        df_excel = pd.read_excel(excel_path)
        ordered_filenames = df_excel.iloc[:, 0].dropna().astype(str).tolist()
        print(f"Successfully loaded {len(ordered_filenames)} filenames in order from the Excel sheet.")

        for img_name in ordered_filenames:
            img_name = img_name.strip()
            img_path = os.path.join(folder_path, img_name)

            if not os.path.exists(img_path):
                print(f"File skipped (not found in directory): {img_name}")
                results.append([img_name, "Error: File not found in directory"])
                continue

            try:
                print(f"Processing with Claude: {img_name}...")

                # Load and convert image
                media_type, b64_data = load_image_for_claude(img_path)

                # API request to Claude
                response = client.messages.create( 
                    model=MODEL,
                    max_tokens=100,
                    messages=[{
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": b64_data,
                                },
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }],
                )

                # Extract prediction response text
                api_response_text = "".join(
                    block.text for block in response.content if block.type == "text"
                ).strip() or "No response text"
                
                results.append([img_name, api_response_text])

            except Exception as e:
                print(f"Error processing {img_name}: {e}")
                results.append([img_name, f"Error: {e}"])

            # Rate-limit protection / Cooldown
            time.sleep(1)

        # Save results to output CSV
        output_csv = 'road_analysis_results.csv'
        with open(output_csv, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['File Name', 'API Response'])
            writer.writerows(results)

        print(f"\nProcessing complete! Results saved to {output_csv}.")

    except Exception as e:
        print(f"An error occurred while reading the Excel sheet or executing: {e}")
