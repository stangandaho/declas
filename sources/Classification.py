import sys, os, json
from pathlib import Path
parent_dir = os.path.dirname(os.path.dirname(__file__))
sys.path.append(parent_dir)
from Bases import (extract_video_frames, save_detection_json, dect_or_clf_dict, write_image)
from i18n import tr

PROGRESS_MARK = "[[progress]]"     # log lines starting with this go to the status bar only

# Model-extension inference

def summarise_extension_detections(detections: list,
                                     image_path: str,
                                     source_video=None) -> dict:
    """Convert an adapter's detection list into the Declas JSON format.

    Groups detections by species (counting multiple individuals), then wraps
    each group in a dect_or_clf_dict entry keyed by  <stem>_<species>.
    Individual detection dicts (with bbox/confidence) are preserved under the
    'detections' key for downstream use (e.g. distance estimation).
    """
    class_dict: dict[str, list] = {}
    for det in detections:
        sp = det.get("species", "Unknown")
        if sp not in class_dict:
            class_dict[sp] = []
        class_dict[sp].append(det)

    image_id = Path(image_path).stem
    all_cfl = {}
    for species, dets in class_dict.items():
        entry = dect_or_clf_dict(image_path=image_path,
                                 image_id=image_id,
                                 count=len(dets),
                                 source_video=source_video,
                                 category=species)
        entry["species"] = species
        entry["detections"] = dets
        all_cfl[f"{image_id}_{species}"] = entry
    return all_cfl


def draw_and_save_annotated(image_path: str, detections: list) -> None:
    """Draw bounding boxes from an adapter's output and save the annotated image."""
    import cv2
    import numpy as np
    from PIL import Image

    img = np.array(Image.open(image_path).convert("RGB"))
    for det in detections:
        bbox = det.get("bbox")
        if bbox:
            x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
            # Boxes drawn by the user are orange and carry no confidence score
            color = (255, 140, 0) if det.get("manual") else (0, 200, 50)
            conf = det.get("confidence")
            label = det.get("species", "")
            if conf is not None:
                label = f"{label} {conf:.2f}"
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            cv2.putText(img, label, (x1, max(y1 - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    out_dir = Path(Path(image_path).parent, "detections")
    out_dir.mkdir(exist_ok=True)
    write_image(out_dir / Path(image_path).name, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def extension_single_classification(image_path: str, adapter,
                                     conf_thres: float,
                                     source_video=None,
                                     class_filter=None,
                                     country=None) -> dict:
    """Run a model-extension adapter on one image.

    Saves the annotated image to  <img_dir>/detections/<img_name>  and,
    when source_video is None, writes the result to  <img_dir>/detections.json.

    Returns the result dict (same format as single_classifications).
    """
    adapter.country = country        # models with a country list keep only its species
    detections = adapter.predict_single(image_path, conf_thres)
    if class_filter:
        detections = [d for d in detections if d.get("species") in class_filter]
    draw_and_save_annotated(image_path, detections)

    result = summarise_extension_detections(detections, image_path,
                                              source_video=source_video)
    if source_video is None:
        # Replace only this image's entries: the other images of the folder keep theirs
        json_path = Path(image_path).parent / "detections.json"
        existing = {}
        if json_path.exists():
            try:
                with open(str(json_path), "r", encoding="utf-8") as f:
                    existing = json.load(f)
            except Exception:
                existing = {}
            if not isinstance(existing, dict) or "Image path" in existing:   # legacy flat format
                existing = {}
        name = Path(image_path).name
        existing = {key: entry for key, entry in existing.items()
                    if not (isinstance(entry, dict)
                            and Path(entry.get("media_path", "")).name == name)}
        existing.update(result)
        save_detection_json(save_dir=Path(image_path).parent, to_save=existing)
    return result


PROGRESS_FILE = "detections_progress.jsonl"   # one line per finished image, removed when the folder is done
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def plain_json(value):
    """json.dumps fallback for numpy numbers and arrays some adapters return."""
    return value.tolist() if hasattr(value, "tolist") else str(value)


def load_progress(folder: Path, run_key) -> dict:
    """Raw detections per image name from an unfinished run with the same settings, else {}."""
    path = folder / PROGRESS_FILE
    if not path.exists():
        return {}
    done = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f):
            try:
                record = json.loads(line)
            except ValueError:          # a line cut short by a crash
                continue
            if n == 0:
                if record.get("run") != run_key:
                    return {}           # another model or threshold: start again
                continue
            done[record["image"]] = record["detections"]
    return done


def extension_batch_classification(data_path: str, adapter,
                                    conf_thres: float,
                                    extension: str = ".JPG",
                                    class_filter=None,
                                    log_queue=None,
                                    run_key=None,
                                    country=None) -> dict:
    """Run a model-extension adapter on every image in data_path.

    Each image's result is written to PROGRESS_FILE as soon as it is done, so a run stopped
    (Declas closed, crash, power cut) continues where it stopped next time, as long as the
    model and settings (run_key) are the same. At the end the merged detections.json is
    written and the progress file removed. Progress goes to log_queue as a status line.
    """
    folder = Path(data_path)
    adapter.country = country        # models with a country list keep only its species
    images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)

    def report(text, status=False):
        if log_queue:
            log_queue.put((PROGRESS_MARK if status else "") + text)

    owner = next(c for c in type(adapter).__mro__ if "predict_batch" in c.__dict__)
    if owner.__name__ != "ModelAdapter":        # an adapter with its own predict_batch: no resume
        results = adapter.predict_batch(data_path, conf_thres, extension)
    else:
        results = load_progress(folder, run_key)
        if results:
            report(tr("{folder}: continuing, {done} of {total} images were already done").format(
                folder=folder.name, done=sum(1 for p in images if p.name in results), total=len(images)) + "\n")
        progress_path = folder / PROGRESS_FILE
        with open(progress_path, "a" if results else "w", encoding="utf-8") as f:
            if not results:
                f.write(json.dumps({"run": run_key}, default=plain_json) + "\n")
            for i, img in enumerate(images, 1):
                if img.name not in results:
                    line = json.dumps({"image": img.name, "detections": adapter.predict_single(str(img), conf_thres)},
                                      default=plain_json)
                    detections = json.loads(line)["detections"]       # plain numbers, as when resumed
                    f.write(line + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                    results[img.name] = detections
                    shown = [d for d in detections if d.get("species") in class_filter] if class_filter else detections
                    try:
                        draw_and_save_annotated(str(img), shown)
                    except Exception:
                        pass
                report(tr("{folder}: image {done} of {total}").format(
                    folder=folder.name, done=i, total=len(images)), status=True)
        results = {Path(name).stem: dets for name, dets in results.items()}

    to_save: dict = {}
    for img in images:
        if img.stem not in results:
            continue
        detections = results[img.stem]
        if class_filter:
            detections = [d for d in detections if d.get("species") in class_filter]
        if owner.__name__ != "ModelAdapter":
            try:
                draw_and_save_annotated(str(img), detections)
            except Exception:
                pass
        entry = summarise_extension_detections(detections, str(img), source_video="__batch__")
        if not entry:
            empty = dect_or_clf_dict(image_path=str(img), image_id=img.stem,
                                     count=0, source_video="__batch__", category="Empty")
            empty["species"] = "Empty"
            empty["detections"] = []
            entry = {img.stem: empty}
        to_save.update(entry)

    save_detection_json(save_dir=data_path, to_save=to_save)
    (folder / PROGRESS_FILE).unlink(missing_ok=True)
    return to_save


def extension_video_classification(video_path: str, adapter,
                                    conf_thres: float,
                                    vid_stride: int = 5,
                                    log_queue=None,
                                    class_filter=None,
                                    country=None) -> dict:
    """Extract frames from a video and run an extension adapter on each frame."""
    video_path = Path(video_path)
    adapter.country = country        # models with a country list keep only its species
    frames = extract_video_frames(video_path, vid_stride=vid_stride)

    if not frames:
        if log_queue:
            log_queue.put(tr("No frames extracted."))
        return {}

    if log_queue:
        log_queue.put(tr("Running inference on {count} frames…").format(count=len(frames)))

    to_save: dict = {}
    for done, fpath in enumerate(frames, 1):
        if log_queue:
            log_queue.put(PROGRESS_MARK + tr("{video}: frame {done} of {total}").format(
                video=video_path.name, done=done, total=len(frames)))
        detections = adapter.predict_single(fpath, conf_thres)
        if class_filter:
            detections = [d for d in detections if d.get("species") in class_filter]
        draw_and_save_annotated(fpath, detections)
        result = summarise_extension_detections(detections, fpath,
                                                  source_video=str(video_path))
        to_save.update(result)

    # Merge into the video-directory detections.json
    if to_save:
        json_path = Path(video_path.parent, "detections.json")
        existing = {}
        if json_path.exists():
            try:
                with open(str(json_path), "r") as f:
                    existing = json.load(f)
                if "Image path" in existing:
                    existing = {}
            except Exception:
                pass
        existing.update(to_save)
        save_detection_json(save_dir=str(video_path.parent), to_save=existing)

    if log_queue:
        log_queue.put(tr("🎉 Video processed."))

    return to_save