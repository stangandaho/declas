# Declas tutorial: scene-by-scene script

Based on the Docs page (docs/docs.html) and checked against Declas 1.5.0.

**Format:** one main video, "From SD card to analysis table" (about 6–7 min), plus short optional clips for the advanced features (1–2 min each).
Each scene has three parts:

- **Record:** what you do on screen (your screen recording).
- **Voice:** the narration (generated in Higgsfield). Each scene's voice is a separate audio clip, so any line can be redone on its own.
- **Visual:** anything generated in Higgsfield instead of recorded.

---

## Before recording

- [ ] A sample station folder with ~20–40 images, e.g. `Survey_2024/SD30/`. Include an empty image, an image with several animals, an image with two species, and one image with an animal the model misses (for the box-drawing scene).
- [ ] A copy of the same folder **without** any `detections.json`, `detections/` or `.csv`, so you can show a clean first run. Keep a processed copy as a backup.
- [ ] For the "first launch" scene, either temporarily remove MegaDetector 6b in Models › Extensions › Installed, or skip the download and say "if no model is installed yet…".
- [ ] Window at 1920×1080 (or maximised), Light theme, clean desktop, notifications off.
- [ ] **Hide GPS coordinates.** Don't open the Metadata or Map tab on sensitive sites, or blur them while editing (the Docs warn about this too).
- [ ] Turn on the notification sound in Setting › General if you want the completion sound in the video.
- [ ] Record each scene as a separate clip and name it after its scene number (`S03.mp4` …).

---

## Main video: From SD card to analysis table

### S01 · Intro (0:00–0:15)
- **Visual:** Higgsfield clip of a camera trap strapped to a tree in a savanna at dawn, an animal walking past, the shutter flash. Then the Declas logo (`media/logo.png`) with the title "Declas: camera trap AI, step by step".
- **Voice:** "Camera traps give you thousands of images, and most of them are empty. Declas uses AI to find the animals, name the species and turn your survey into an analysis-ready table. All of it on your own computer, offline."

### S02 · What you'll learn (0:15–0:30)
- **Visual:** a title card with four steps: *Install a model → Set parameters → Run → Review and export.*
- **Voice:** "In this video we'll install a model, choose the settings, run Declas on a folder of images, check and correct the results, and export a CSV table."

### S03 · The interface (0:30–1:05)
- **Record:** the Declas window empty. Slowly move the mouse over each area and pause about 2 s on each: menu bar (File, Setting, Models) → toolbar → folder tree → thumbnail area → viewer → right-hand tabs (Metadata, Map, Inference, Custom Tags) → Activity log → status bar.
- **Voice:** "Here's the main window. At the top are the menus, File, Setting and Models, and below them the toolbar. On the left are your folders and thumbnails, the viewer is in the centre, and the side panel on the right has four tabs: Metadata, Map, Inference and Custom Tags. Progress messages appear in the activity log and the status bar."
- **Edit tip:** add a highlight box or zoom on each area.

### S04 · Install a model (1:05–1:50)
- **Record:** Models › Extensions → **Available** tab → type `megadetector` in search → show the MegaDetector 6b card (region, size, licence, classes) → click **Download** → progress bar → **Installed ✓**. Optionally clear the search, type `Africa` and show the Sub-Saharan Africa card.
- **Voice:** "Declas doesn't ship with a fixed model. You install the one you need. Open Models, then Extensions, and go to the Available tab. Each card shows the region, size, licence and the species it recognises. If there's a species model for your region, take it. Otherwise MegaDetector 6b is a good start: it separates animals, people and vehicles from empty images. Click Download, and a few seconds later it's installed."
- **Edit tip:** cut the waiting part of the download.

### S05 · Inference parameters (1:50–2:50)
- **Record:** Setting › Inference parameters. Set **Task** to Detection → pick **MegaDetector 6b** in Model → point at Confidence threshold (0.55) → untick **person** and **vehicle** in Classes of interest → point at Process video / Frame stride → tick **Run on main directory** → show Device → **Save**.
- **Voice:** "Next, open Setting, Inference parameters. The task has to match the model: Detection for MegaDetector, Classification for a species model. Choose the model you just installed. The confidence threshold drops weak detections; 0.55 is a good start. Lower it if animals are missed, raise it if you get false alarms. Untick person and vehicle to keep only animals. Tick Run on main directory, because our images sit straight in one folder, as they come off the SD card. If you have an NVIDIA graphics card, choose cuda for speed. Then click Save."

### S06 · Two ways to organise your data (2:50–3:20)
- **Visual:** an animated diagram (title card) showing the two layouts side by side.
  - Mode A: `Survey_2024/SD30/` → images (option **ticked**)
  - Mode B: `Project/Station/Species/` → images (option **unticked**)
- **Voice:** "A quick word on folders. With Run on main directory ticked, Declas processes the images in the folder you select. That's the usual case for one station. If your images are already sorted into project, station and species folders, untick it and select the project folder. Declas then visits every station, and the species column comes from your folder names."

### S07 · Run on one image first (3:20–3:50)
- **Record:** **Select directory** → choose `SD30` → click a thumbnail with an animal → **Run on current media** → status bar "Running…" → "Done ✅" → the Inference tab shows a card.
- **Voice:** "Before processing a whole survey, try one image. Select your folder, click an image, then Run on current media. In a moment the result appears in the Inference tab. It's a quick way to check your threshold."

### S08 · Run the whole folder (3:50–4:20)
- **Record:** click **Run folder(s)** → the activity log shows "🔄 Processing: SD30" → keep browsing thumbnails while it runs → status bar "Completed successfully" (notification sound).
- **Voice:** "Happy with it? Click Run folder(s). Processing runs in the background, so you can keep browsing. The log shows each folder, and the status bar tells you when it's finished."
- **Edit tip:** speed up the waiting part (×4–×8) with a small "sped up" label.

### S09 · Review the results (4:20–5:05)
- **Record:** click through several thumbnails: one with a single animal, one with several individuals (count > 1), the empty one (species **Empty**, count 0). Click **View** to show the boxes with confidence scores. Turn on **Zoom lens** and hover over a small or distant animal.
- **Voice:** "Click any image and open the Inference tab: one card per species, with the number of individuals. Empty images are kept, recorded as Empty with a count of zero, so they still appear in your table. Click View to see the boxes and confidence scores. Your original images are never changed; the annotated copies go into a detections sub-folder. For small or distant animals, turn on the zoom lens."

### S10 · Correct mistakes (5:05–5:50)
- **Record:** on one image, change the **Species** text and the **Count** → **Add species** to add a card → **–** to remove a card. Then on the image with the missed animal: **Draw bounding box** → drag a rectangle → choose the species in the dialog. Then **Delete bounding box** → hover over a wrong box (it highlights) → click.
- **Voice:** "The model won't always be right, and fixing it takes seconds. Type a new species name or change the count, add a species the model missed, or remove a wrong entry. If an animal has no box, click Draw bounding box, drag around it and pick the species. To remove a false detection, use Delete bounding box and click it. Every change is saved automatically and counted in your report."

### S11 · Build the table (5:50–6:30)
- **Record:** click **Build table** → the confirmation message with the file name → open the CSV in Excel → scroll the columns: media, species, count, date, time, time_radian.
- **Voice:** "Finally, click Build table. Declas merges all results and corrections into one CSV in your folder, with a new file each time, so nothing is overwritten. Each row is one species in one image, with date, time, GPS and, for activity analysis, the time of day as an angle. It opens directly in Excel, R or Python."

### S12 · Outro (6:30–6:50)
- **Visual:** a Higgsfield clip (an animal in front of the camera fading into a spreadsheet), then an end card: *"Download Declas at [website] · Full documentation: Docs page"* and short titles for the advanced clips.
- **Voice:** "That's it: from a folder of camera trap images to a table ready for analysis. Declas also handles videos, custom tags, distance estimation and temperature reading. See the short videos and the documentation to learn more. Download it free from the Declas website."

---

## Optional short clips (one per feature)

### C1 · Custom tags (~1:15)
- **Record:** Setting › Tags → **Add tag** `sex`, type Text, predefined values `male, female` → **Add tag** `distance_m`, Decimal number → **Save**. Open an image → **Custom Tags** tab → pick *male* → **Add entry** → *female*. Build table → show `sex_male` / `sex_female` columns.
- **Voice:** "Tags let you record your own observations, such as sex, age class or behaviour, and they become columns in your table. Open Setting, Tags, add a tag, choose its type and, if you like, a list of values. Then fill it in from the Custom Tags tab, with one entry per individual. In the table, each listed value becomes its own zero-or-one column, ready for analysis."

### C2 · Separate empty images (~0:45)
- **Record:** after a run, click **Target or No target split** → show `has_target/` and `no_target/` in File Explorer.
- **Voice:** "Most camera trap images are empty. After a run, click the split button: Declas copies images with animals to has_target and the empty ones to no_target. Your originals stay where they were."

### C3 · Videos (~1:00)
- **Record:** Inference parameters → **Process video** ticked, **Frame stride** 30 → Save. Click a video thumbnail, play it, use the seek bar → Run folder(s) → show the `frames/` folder and rows with `media_type = video` in the CSV.
- **Voice:** "Declas reads videos too. Tick Process video and choose a frame stride. At 30 frames per second, a stride of 30 means one frame per second. Declas extracts those frames, analyses each one and gives each its own date and time."

### C4 · Temperature extraction (~1:00)
- **Record:** tick **Extract temperature** → Save → run an image → accept the one-time download (~16 MB) → Inference tab shows **Temperature (°C)** → correct a value. In the CSV show `temperature_c`, `ocr_raw_text`, `ocr_flag`.
- **Voice:** "Most camera traps print the temperature on the image but don't store it in the file. Tick Extract temperature, and Declas reads it from the info strip after detection, converting Fahrenheit if needed. You can correct any value in the Inference tab, and doubtful readings are flagged in the table."

### C5 · Distance estimation (~2:00)
- **Record:** tick **Estimate** → choose the Depth model → click **?** briefly → **Field of view and reference points** → **Add station** `SD30`, FOV `48` → **Set points…** → **Choose image…** → click 3 reference objects and type their distances → OK → Save → run → show `distance_m` and `distance_method` in the CSV.
- **Voice:** "For distance sampling, Declas can estimate how far each animal is from the camera. For each station you need at least three fixed objects, such as a tree or a rock, whose distance you measured in the field. Tick Estimate, choose the depth model, add the station with its camera's field of view, then click each reference object and enter its distance. After detection, every individual gets its own distance in metres."
- **Visual (optional):** a Higgsfield clip of a ranger measuring the distance to a tree with a rangefinder in front of a camera trap.

### C6 · Install Declas (~1:00, per system)
- **Record:** download from the website → run the installer → on Windows show SmartScreen **More info → Run anyway** → launch from the Start menu.
- **Voice:** "Download Declas for your system from the website and run the installer. Windows may show a SmartScreen warning the first time: click More info, then Run anyway. You only need to do this once."

---

## Assembly notes

- Generate narration scene by scene with the same Higgsfield voice; also make a French version from the French Docs (docs/fr).
- Add captions (narration text = subtitles).
- Music: quiet background under the intro and outro only, off during explanations.
- Before generating anything in Higgsfield, check the credit cost: 12 narration clips + about 3 visual clips for the main video.
