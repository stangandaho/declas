"""Speed of each animal from its positions in a sequence of images (for the REM).

Each report row is one animal in one image, with its position seen from above
(x_m sideways, y_m forward, from distance and angle). Images of the same station and
species taken at most SEQUENCE_GAP_S apart form a sequence. In a sequence each animal
is followed from image to image by its nearest position, and its speed is the length of
its path divided by the time taken:

    speed = sum of the steps / time between its first and last known positions

Camera times are whole seconds, so a burst can stamp several images with the same
second: their steps still count in the path, and the time is taken over the whole
track. A track within a single second has no speed. Steps from or to an image without
a position are not counted.
"""

import math
import re
from datetime import datetime, timedelta
from pathlib import Path

SEQUENCE_GAP_S = 60          # images further apart than this start a new sequence
MAX_SPEED_M_S = 15.0         # a link faster than this is two different animals, not one
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI", ".MOV", ".MKV")

SPEED_COLUMNS = ("sequence_id", "individual", "path_m", "duration_s", "speed_m_s")
frame_rates = {}


def video_frame(media_path):
    """(source video, frame number) for a frame extracted by Declas
    (<video folder>/frames/<video name>_f000030.jpg), else None."""
    path = Path(media_path)
    found = re.fullmatch(r"(.+)_f(\d+)", path.stem)
    if path.parent.name != "frames" or not found:
        return None
    for suffix in VIDEO_SUFFIXES:
        video = path.parent.parent / (found.group(1) + suffix)
        if video.exists():
            return video, int(found.group(2))
    return None


def frame_rate(video):
    if video not in frame_rates:
        import cv2
        capture = cv2.VideoCapture(str(video))
        frame_rates[video] = capture.get(cv2.CAP_PROP_FPS) or 0.0
        capture.release()
    return frame_rates[video]


def taken_at(row):
    """When the image was taken. A video frame's time is stored to the second; its
    fraction of a second comes back from its frame number and the video's frame rate."""
    try:
        when = datetime.strptime(f"{row.get('date')} {row.get('time')}", "%Y:%m:%d %H:%M:%S")
    except (TypeError, ValueError):
        return None
    frame = video_frame(row.get("media_path") or "")
    if frame:
        fps = frame_rate(frame[0])
        if fps > 0:
            when += timedelta(seconds=(frame[1] / fps) % 1)
    return when


def station_of(row):
    """The "station" column, else the image's folder (a video's folder for its frames)."""
    folder = Path(row["media_path"]).parent
    return row.get("station") or (folder.parent.name if folder.name == "frames" else folder.name)


def position(row):
    x, y = row.get("x_m"), row.get("y_m")
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not (math.isnan(x) or math.isnan(y)):
        return float(x), float(y)
    return None


def link(tracks, animals, seconds):
    """Pair each animal of the new image with the nearest end of a track (closest pairs
    first, each used once). animals: [(row index, position)]. Returns {row index: track}."""
    pairs = []
    for t, track in enumerate(tracks):
        end = track["last"]
        for i, pos in animals:
            if end is not None and pos is not None:
                d = math.dist(end, pos)
                if seconds <= 0 or d <= MAX_SPEED_M_S * seconds:
                    pairs.append((d, t, i))
    linked, used = {}, set()
    for d, t, i in sorted(pairs):
        if t not in used and i not in linked:
            linked[i] = t
            used.add(t)
    return linked


def add_speeds(rows):
    """Add the SPEED_COLUMNS to every row (a list of dicts, one per animal per image).

    Rows are grouped by station (the "station" column, else the image's folder) and
    species, then cut into sequences. Rows without a time or a position get a sequence
    but no speed.
    """
    for row in rows:
        for col in SPEED_COLUMNS:
            row[col] = None
    groups = {}
    for n, row in enumerate(rows):
        when = taken_at(row)
        if when is None or not row.get("media_path"):
            continue
        station = station_of(row)
        groups.setdefault((station, row.get("species")), []).append((when, row["media_path"], n))

    for (station, species), items in groups.items():
        items.sort()
        sequences, current, last_time = [], [], None
        for when, media, n in items:
            if last_time is not None and (when - last_time).total_seconds() > SEQUENCE_GAP_S:
                sequences.append(current)
                current = []
            current.append((when, media, n))
            last_time = when
        if current:
            sequences.append(current)

        for sequence in sequences:
            sequence_id = f"{station}_{species}_{sequence[0][0].strftime('%Y%m%d_%H%M%S')}"
            images = {}
            for when, media, n in sequence:
                images.setdefault((when, media), []).append(n)
            tracks, previous = [], None
            for (when, media), members in sorted(images.items()):
                animals = [(n, position(rows[n])) for n in members]
                seconds = (when - previous).total_seconds() if previous else 0.0
                linked = link(tracks, animals, seconds) if tracks else {}
                for n, pos in animals:
                    if n in linked:
                        track = tracks[linked[n]]
                        if pos is not None and track["last"] is not None:
                            track["path"] += math.dist(track["last"], pos)
                        track["last"] = pos if pos is not None else track["last"]
                    else:
                        track = {"rows": [], "last": pos, "path": 0.0, "first_seen": None, "last_seen": None}
                        tracks.append(track)
                    if pos is not None:
                        track["first_seen"] = track["first_seen"] or when
                        track["last_seen"] = when
                    track["rows"].append(n)
                previous = when
            for i, track in enumerate(tracks, 1):
                seconds = ((track["last_seen"] - track["first_seen"]).total_seconds()
                           if track["first_seen"] else 0.0)
                for n in track["rows"]:
                    rows[n]["sequence_id"] = sequence_id
                    rows[n]["individual"] = i
                    if seconds > 0:
                        rows[n]["path_m"] = round(track["path"], 2)
                        rows[n]["duration_s"] = round(seconds, 1)
                        rows[n]["speed_m_s"] = round(track["path"] / seconds, 3)
    return rows
