# Changelog

## v1.6.2

### Bug Fixes
- Extract temperature failed on Windows ("DLL load failed while importing onnxruntime_pybind11_state"); the Windows build now ships a recent Visual C++ runtime, which also fixes SpeciesNet for good
- installing a new version over an old one could leave the old version in place; the installer now closes Declas and removes the previous version first, keeping downloaded models and settings
- Build table during a run gave a table without the distances and temperatures not yet written; Declas now asks to wait until the run has finished

## v1.6.0

### New Features
- 33 new regional species models in the Extensions window: SpeciesNet, Sub-Saharan Drylands, African tropical forests (DeepForestVision v1), DeepFaune v1.2, v1.3 and v1.4, Hawaiʻi, Victoria, Top End savanna, Queensland Wet Tropics, Australia (WildObs National, 46 species), Tasmania (large and small), Australia (AWC135), Central India, Gifu (Japan), Kyrgyzstan, Turkmenistan, Western USA, US Southwest borderlands, Midwest US drift fences, Peruvian Andes, Subarctic and low Arctic Canada, New Zealand invasives (two models), Namibia (Skeleton Coast), Colombian Amazon and small animal cameras, DeepFaune New England (USA), DeepFaune-SSA v1.2 (sub-Saharan Africa), DeepFaune-UK v1.3, CameraTrapDetectoR v3 (North America) and TrapperAI (Europe)
- most models first find the animals with MegaDetector v5, then name every animal found; CameraTrapDetectoR and TrapperAI find and name animals in one step
- Batch change: select thumbnails with Ctrl+click or Shift+click, then copy the open image's corrections (species and counts, custom tags, hand-drawn boxes, temperature) to all of them in one step
- Undo and Redo buttons in the toolbar (Ctrl+Z, Ctrl+Y) for species and count edits, drawn and deleted boxes, custom tags, temperature and batch changes
- an Estimate distance button when you draw a box by hand: the new animal gets its distance in the report, like detected ones
- Validate menu: measure how accurate the AI is on your own images. Review a random sample blind (the AI's answer hidden), then see precision and recall per label with 95% confidence intervals, a confusion matrix, count accuracy and the best confidence threshold, and compare other installed models on the same images
- videos: the status bar shows the frame being processed, video frames keep their fraction of a second for speed, and distances are not given when the reference points were set on an image of another shape (a photo for video frames: reference_image_differs)
- reference points can be set on a video: Choose image… accepts a video and takes an image near its end
- speed of each animal for the random encounter model (REM): the table groups images into sequences, follows each animal from image to image and gives its path, duration and speed in m/s (columns sequence_id, individual, path_m, duration_s, speed_m_s)
- the angle to each animal is given whenever the station's field of view is known, even when its distance is not (failed calibration, or no reference points)
- Country of each station (Stations table): SpeciesNet keeps only the animals found in that country, moving up to the genus, family, order or class when the most likely species does not live there (no more moose or Steller's jay in Africa)
- Fast detection option in Inference parameters: species models that first find the animals with MegaDetector 5 can use MegaDetector 6b instead, two to three times faster on a CPU
- the status bar shows how many images a species model has processed ("image 37 of 137")
- runs save each image's result as soon as it is done: if Declas is closed, crashes or loses power, running the folder again continues where it stopped
- closing Declas during a run asks first, then stops the run completely (before, it went on hidden in the background)
- Help menu: Documentation, Donate to Declas, Check Declas Version and About Declas
- when Declas starts online and a newer version is on the website, it offers to open the download page
- distance estimation also gives each animal's horizontal angle from the camera axis and its position seen from above (`angle_deg`, `x_m`, `y_m`; needs the field of view), to follow movement and speed (REM) or position (REST)
- `distance_method` also reports `extrapolated` (the animal is nearer or farther than every reference point) and `below_d_min` (its feet are out of frame, so it is nearer than the nearest visible ground); the new `d_min_m` column gives that distance, measured on the station's reference image

### Improvements
- Namibia, New Zealand and Colombian Amazon models now classify each animal instead of the whole photo
- a reference point is skipped only when it falls on the animal itself, not anywhere in its box, so animals close to the camera now get a distance
- an image whose distance cannot be calibrated shows `calibration_failed` in the report instead of an empty cell
- Depth Anything V2 (relative) is now the only depth model, under the name Depth Anything V2. The Metric Outdoor model is retired: it was less accurate, and the reference-point calibration replaces its own scale. Saved settings switch automatically

### Bug Fixes
- distance: when the reference points looked equally far to the depth model, the fit was arbitrary and gave impossible distances (0.01 m); such images now get no distance (calibration_failed)
- temperature: a large change between two images hours apart (cool night, hot afternoon) was flagged as a misreading ("jump"); only images taken within an hour are compared now
- deleting a species from the Inference tab was not saved: the species came back in the report; deleting the last one now marks the image as Empty
- renaming a species left the old name on its boxes and on the annotated image
- an interrupted model download was kept as if complete, so the model failed to load; it is now discarded and can be downloaded again
- the Snapshot Serengeti model failed on every image
- the Colombian Amazon and AI4G Amazon models could not load; both are replaced by the new Colombian Amazon model
- the Peruvian Amazon model is removed from the list, as it needs TensorFlow, which Declas does not include
- Extensions window: the download progress text was hidden by the filled bar (it is now above a thin bar), and the list of models ended in a long blank space
- sky or far background in an animal's box made the animal seem farther away (for example 9 m instead of 5 m)
- a reference point clicked on the printed info strip read the strip instead of the ground
- MegaDetector 5a, 5b and 6b, the DeepFaune v1.1 detector, and the Iran, Namib Desert and New Zealand models received images with red and blue swapped; classifiers could name a different species on colour images
- Split never sorted any image (it looked for a field that detections.json no longer has), and its error was hidden behind a success message
- running detection or classification on a single image replaced the folder's detections.json, losing the results and corrections of every other image
- in the table, a count corrected above the number of detected boxes lost the extra animals; each now gets its own row, without a distance
- temperature: on cameras that print a strip at both edges (Reconyx), images read before the right strip was found are read again with it
- temperature: a reading where a letter often mistaken for a digit touches the number ("N1°C" for 21 °C) is flagged `digit_misread`

## v1.5.0

### New Features
- distance estimation now follows the reference-point calibration of Shahabaz et al. (2026), *Ecological Informatics* 96, 103846 (https://doi.org/10.1016/j.ecoinf.2026.103846)
- animal distance is the median depth over the animal's pixels, and the camera's field of view converts depth into the true straight-line distance
- new `distance_method` column in the report (`calibrated`, `no_reference_points`, `calibration_failed`)
- Depth Anything V2 (relative), the most accurate setup in the paper
- Reads the temperature printed on the image info strip (°C, °F or both; EXIF temperature is used first when present); option in Inference parameters, models downloaded on first use; adds `temperature_c`, `ocr_raw_text` and `ocr_flag` to the report
- temperature field in the Inference tab to check or correct each image's temperature; corrections are kept when OCR runs again

### Improvements
- redesigned interface: black-and-white light and dark themes, sharp vector icons, clearer Custom Tags and Field of View dialogs
- the interface now scales with the Windows display setting (125%, 150%...), so icons are no longer tiny
- separate Run toolbar; toolbars can be moved, and hidden buttons are reachable with a » button
- Montserrat font in menus, flat tooltips and dropdown lists that open below the field
- report CSV opens correctly in Excel (accents and the ℃ sign)

### Bug Fixes
- annotated images were not saved in folders with accented names (e.g. "Caméra"), leaving the detections folder empty
- on a single-image run, the image's folder is now always used as the station
- selecting a single image shows only that image again, not the whole folder
- missing or outdated settings no longer make the Inference parameters window close the app

## v1.4.1

### New Features
- new model extension: DeepForestVision v2 (MegaDetector v5 + DINOv3 classifier, 61 African tropical-forest taxa)
- new models published in the Extensions window can be installed without updating Declas: the adapter is downloaded together with the weights

### Improvements
- publishing guide (in the app and on the website) updated for the new install process

## v1.4.0

### New Features
- draw bounding boxes around animals the model missed, and delete wrong ones, directly on the image; each drawn box is saved with its species to `detections.json` and counted in the report
- image and video thumbnails in the sidebar, with the open media highlighted; the folder tree now shows folders only
- French interface (Setting > General > Language, applied after restart)
- search field in the Extensions window to find a model by name, region, author, task or species
- new model extension: Sub-Saharan Africa Wildlife Detector v1 (36 classes, ONNX)

### Improvements
- narrower sidebar with a thin separator, giving more room to the image
- Previous / Next now go through files in name order, matching the thumbnails

## v1.3.1

### Bug Fixes
- distance estimation now works on single images (not only batch folders)
- distance sampled at the bottom-centre of the bounding box (ground contact) instead of the bbox centre
- FOV correction now applies to all stations when a single FOV entry is defined; a warning is shown in the status bar when no station name matches
- fixed station name resolution: `Run on main directory` mode uses the selected folder as the station; nested mode (`project/station/species/`) uses the correct station level
- fixed stacked floating windows appearing when switching task type between Detection and Classification
- depth model image loader now force-reads pixels before passing to the processor, preventing crashes on camera-trap images with unusual colour profiles or ICC metadata
- manual `distance_m` tags no longer overwrite auto-estimated distances in the report; they are appended as additional rows for undetected individuals
- report CSV filename changed to `task_YYYYMMDD_HHMMSS.csv` to avoid overwriting previous results

### Improvements
- new toolbar button to clear all detection/classification reports (`.json` and `.csv`) under the current folder
- batch run with distance estimation enabled skips re-detection if `detections.json` files already exist and goes straight to distance estimation

## v1.3.0

### New Features
- depth model integration for estimating subject distance from the camera; selectable depth model and per-station field-of-view (FOV) table in inference parameters
- replaced raw JSON editor with editable species/count cards; each card shows a species name field and a count spinner, supports adding and removing entries, and auto-saves to the JSON file on every change
- download and manage model weights at runtime via the Extensions dialog; bundled and online registries are merged so locally bundled adapters always appear even without internet
- notification sound informing operation end