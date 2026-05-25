import os
import sys
import zipfile
import shutil

# Avoid encoding errors on Windows terminal
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

# Resolve paths dynamically
script_dir = os.path.dirname(os.path.abspath(__file__))
# Si_моделювання is the parent of workspace
base_dir = os.path.dirname(os.path.dirname(script_dir))

docx_path = os.path.join(base_dir, "стаття", "BifNS article.docx")
output_dir = os.path.join(base_dir, "стаття", "figures")
os.makedirs(output_dir, exist_ok=True)

print(f"Extracting media from {docx_path}...")
with zipfile.ZipFile(docx_path, 'r') as archive:
    media_files = [f for f in archive.namelist() if f.startswith('word/media/')]
    print(f"Found {len(media_files)} media files.")
    
    # Sort them by their original name to keep ordering
    media_files.sort()
    
    for idx, f in enumerate(media_files):
        ext = os.path.splitext(f)[1]
        out_name = f"image_{idx + 1}{ext}"
        out_path = os.path.join(output_dir, out_name)
        
        with archive.open(f) as source, open(out_path, 'wb') as target:
            shutil.copyfileobj(source, target)
        print(f"  Extracted {f} -> {out_name}")
        
        # Convert GIF to PNG for pdflatex compatibility
        if ext.lower() == '.gif':
            try:
                from PIL import Image
                png_path = out_path.rsplit('.', 1)[0] + '.png'
                with Image.open(out_path) as img:
                    img.convert('RGB').save(png_path, 'PNG')
                os.remove(out_path)
                print(f"    Converted GIF to PNG -> {os.path.basename(png_path)}")
            except Exception as e:
                print(f"    Failed to convert GIF to PNG: {e}")

print("Media extraction completed successfully!")
