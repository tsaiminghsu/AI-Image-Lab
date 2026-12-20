"""Stop Gradio from rewriting an uploaded file while an event is reading it.

Gradio stores an upload as <cache>/<content hash>/<name> and first tries os.rename. On Windows that fails when
the destination already exists - the same content uploaded again - and Gradio then copies over the existing file
in a background task, after the upload response has been sent. The event that follows opens a half-written file:
`PIL.UnidentifiedImageError: cannot identify image file ...composite.png`. gr.ImageEditor re-uploads its images
on every event, so the second press of 局部重繪 with the same painting hit it.

Seen with Gradio 6.24.0. Stdlib only at import time, so the tests run without gradio.
"""

import os
import shutil
import uuid


def move_uploaded_files(files, destinations):
    """Replacement for gradio.route_utils.move_uploaded_files_to_cache: a destination is never partly written."""
    for source, dest in zip(files, destinations, strict=False):
        # The directory is named by the content hash, so a same-sized file there is this upload already.
        if os.path.isfile(dest) and os.path.getsize(dest) == os.path.getsize(source):
            os.remove(source)
            continue
        # Missing or left truncated: write beside it, then swap it in at once.
        partial = f"{dest}.{uuid.uuid4().hex}.part"
        shutil.move(source, partial)
        os.replace(partial, dest)


def install():
    """Patch the running Gradio. Returns False, with a printed warning, if its upload code has moved."""
    from gradio import route_utils, routes

    name = "move_uploaded_files_to_cache"
    if not (hasattr(routes, name) and hasattr(route_utils, name)):
        print(f"警告：這版 Gradio 沒有 {name}，上傳競態的修正沒有套用（training/gradio_upload_fix.py）")
        return False
    setattr(routes, name, move_uploaded_files)
    setattr(route_utils, name, move_uploaded_files)
    return True
