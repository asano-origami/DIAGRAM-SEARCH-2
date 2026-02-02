import fitz  # PyMuPDF
from PIL import Image
import os
import uuid

def render_page_to_image(page, dpi=150) -> Image.Image:
    """Render PyMuPDF page to PIL Image"""
    pix = page.get_pixmap(dpi=dpi)
    mode = "RGB" if pix.alpha == 0 else "RGBA"
    img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
    if mode == "RGBA":
        img = img.convert("RGB")
    return img

def tile_image(image: Image.Image, tile_size=512, stride=256):
    """
    Generator that yields (x, y, w, h, tile_image)
    """
    w, h = image.size
    
    # Handle small images
    if w <= tile_size and h <= tile_size:
        yield (0, 0, w, h, image)
        return

    # Sliding window
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            # Adjust if we go out of bounds - actually standard sliding window just stops or clips
            # We want to ensure we don't save tiny slivers
            
            # Standard crop logic
            right = min(x + tile_size, w)
            bottom = min(y + tile_size, h)
            
            box_w = right - x
            box_h = bottom - y
            
            # Skip very small edge tiles
            if box_w < 64 or box_h < 64:
                continue
                
            crop_box = (x, y, right, bottom)
            tile = image.crop(crop_box)
            yield (x, y, box_w, box_h, tile)

def process_pdf(pdf_path: str, output_base_dir: str, dpi=150, tile_size=512, stride=256):
    """
    Process a PDF file: render -> tile -> save.
    Returns list of metadata dicts.
    """
    doc = fitz.open(pdf_path)
    file_name = os.path.basename(pdf_path)
    results = []
    
    # Ensure raw output dir
    images_dir = os.path.join(output_base_dir, "tiles")
    os.makedirs(images_dir, exist_ok=True)
    
    for page_num, page in enumerate(doc):
        # Render
        full_img = render_page_to_image(page, dpi=dpi)
        
        # Tile
        for x, y, w, h, tile in tile_image(full_img, tile_size, stride):
            # Generate unique filename for tile
            tile_id = str(uuid.uuid4())
            tile_filename = f"{tile_id}.jpg"
            save_path = os.path.join(images_dir, tile_filename)
            
            tile.save(save_path, quality=90)
            
            results.append({
                "id": tile_id,
                "pdf_name": file_name,
                "page": page_num + 1,
                "x": x,
                "y": y,
                "width": w,
                "height": h,
                "tile_path": save_path
            })
            
    doc.close()
    return results

def extract_page_with_highlight(pdf_path: str, page_num: int, box: tuple, dpi=72):
    """
    Extract full page image and draw a rectangle around the specific region.
    page_num: 1-indexed
    box: (x, y, w, h) in RGB Image coordinates (at 150 DPI which was used for tiling)
    
    Warning: We need to match the resolution. process_pdf used 150 DPI.
    If we render at different DPI, coordinates must be scaled.
    To be safe and fast, we render at same DPI (150) but might resize for display if too large,
    OR we render at lower DPI (eg 72) and scale the box coordinates down.
    
    Let's stick to 150 DPI to match coordinates exactly:
    """
    try:
        doc = fitz.open(pdf_path)
        page = doc[page_num - 1] # 0-indexed
        
        # Render at same DPI as processing to match coordinate space
        # Processing API default is 150
        pix = page.get_pixmap(dpi=150) 
        
        mode = "RGB" if pix.alpha == 0 else "RGBA"
        img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
        if mode == "RGBA":
            img = img.convert("RGB")
            
        # Draw Rectangle using PIL for better control (or fitz draw_rect but that modifies page object usually)
        from PIL import ImageDraw
        draw = ImageDraw.Draw(img)
        
        # box is (x, y, w, h)
        x, y, w, h = box
        
        # Draw thick red rectangle
        draw.rectangle([x, y, x+w, y+h], outline="red", width=8)
        
        # Draw semi-transparent fill for better visibility? 
        # PIL doesn't do alpha on RGB easily without overlay. 
        # Just outline is fine for now.
        
        return img
    except Exception as e:
        print(f"Error extracting context: {e}")
        return None
