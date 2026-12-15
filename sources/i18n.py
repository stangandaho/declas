"""English / French interface text.

English is written directly in the code. tr() swaps it for French when that
language is selected in Setting > General (applied at the next start).
Strings with values use {placeholders}: tr("Entry {n}").format(n=3).
"""

from PyQt5.QtCore import QSettings
from PyQt5.QtWidgets import (QWidget, QAction, QAbstractButton, QLabel, QLineEdit,
                             QTextEdit, QPlainTextEdit, QGroupBox, QTabWidget, QMenu,
                             QTableWidget)

LANGUAGE = QSettings("Declas", "Declas").value("language", "en", type=str)

FRENCH = {
    # Main window (layout file)
    "Metadata": "Métadonnées",
    "Map": "Carte",
    "Inference": "Inférence",
    "Apply": "Appliquer",
    "View": "Afficher",
    "Edit": "Modifier",
    "Setting": "Paramètres",
    "Appearance": "Apparence",
    "Models": "Modèles",
    "File": "Fichier",
    "Tool Bar": "Barre d'outils",
    "Inference parameters": "Paramètres d'inférence",
    "Language": "Langue",
    "Import": "Importer",
    "Quit": "Quitter",
    "Build table": "Construire le tableau",
    "Dark": "Sombre",
    "Light": "Clair",
    "System": "Système",

    # Toolbar and menus
    "Select directory": "Sélectionner un dossier",
    "Select media": "Sélectionner un média",
    "Select a single image or video": "Sélectionner une image ou une vidéo",
    "Zoom lens": "Loupe",
    "Hover over the image to magnify": "Survolez l'image pour l'agrandir",
    "Draw bounding box": "Dessiner une boîte englobante",
    "Drag on the image to add a box around a missed animal":
        "Faites glisser sur l'image pour encadrer un animal manqué",
    "Delete bounding box": "Supprimer une boîte englobante",
    "Hover a box and click it to delete it": "Survolez une boîte puis cliquez pour la supprimer",
    "Show on map": "Afficher sur la carte",
    "Run on current media": "Exécuter sur le média affiché",
    "Run folder(s)": "Exécuter sur le(s) dossier(s)",
    "Build table from detection/classification": "Construire le tableau des détections/classifications",
    "Clear all detection/classification reports": "Effacer tous les rapports de détection/classification",
    "Target or No target split": "Séparer les médias avec / sans cible",
    "Extensions": "Extensions",
    "Browse and install model extensions from the online registry":
        "Parcourir et installer des extensions de modèles depuis le registre en ligne",
    "Publish": "Publier",
    "Learn how to publish your own model extension":
        "Découvrir comment publier votre propre extension de modèle",
    "Tags": "Étiquettes",
    "Define custom tags": "Définir des étiquettes personnalisées",
    "General": "Général",

    # Inference and tags panels
    "Add species": "Ajouter une espèce",
    "Species": "Espèce",
    "Species name": "Nom de l'espèce",
    "Count": "Nombre",
    "Remove this entry": "Supprimer cette entrée",
    "Custom Tags": "Étiquettes personnalisées",
    " Add entry ": " Ajouter une entrée ",
    "No tags defined. Go to Setting > Tags to add some.":
        "Aucune étiquette définie. Allez dans Paramètres > Étiquettes pour en ajouter.",
    "Entry {n}": "Entrée {n}",
    "Tags saved": "Étiquettes enregistrées",

    # General settings
    "General Settings": "Paramètres généraux",
    "Notification": "Notification",
    "Enable notification sound on completion": "Jouer un son à la fin d'un traitement",
    "Sound:": "Son :",
    "Language:": "Langue :",
    "Theme:": "Thème :",
    "Cancel": "Annuler",
    "OK": "OK",

    # Files, runs and reports
    "Select json file": "Sélectionner un fichier JSON",
    "File imported ✅": "Fichier importé ✅",
    "Select Folder": "Sélectionner un dossier",
    "All media": "Tous les médias",
    "Images": "Images",
    "Videos": "Vidéos",
    "Error: {error}": "Erreur : {error}",
    "Split applied to {count} image(s) ✅": "Séparation effectuée pour {count} image(s) ✅",
    "File not found: {path}": "Fichier introuvable : {path}",
    "Video processing is disabled. Enable it in Inference Parameters.":
        "Le traitement des vidéos est désactivé. Activez-le dans les paramètres d'inférence.",
    "Running…": "Exécution…",
    "Extension '{name}' weights not downloaded.":
        "Les poids de l'extension « {name} » ne sont pas téléchargés.",
    "Done ✅": "Terminé ✅",
    "Change applied ✅": "Modification appliquée ✅",
    "Clear reports": "Effacer les rapports",
    "Remove all detections.json and *.csv files under:\n{folder}\n\nThis cannot be undone.":
        "Supprimer tous les fichiers detections.json et *.csv dans :\n{folder}\n\n"
        "Cette action est irréversible.",
    "Cleared {count} report file(s) ✅": "{count} fichier(s) de rapport supprimé(s) ✅",
    "Table built successfully and saved at {path}": "Tableau construit et enregistré dans {path}",
    "Extensions reloaded.": "Extensions rechargées.",
    "Completed successfully": "Terminé avec succès",
    "Detections found – running distance estimation…":
        "Détections trouvées : lancement de l'estimation de distance…",
    "No media files found in directory.": "Aucun média trouvé dans le dossier.",
    "Extension weights missing.": "Poids de l'extension manquants.",
    "No media found or error occurred": "Aucun média trouvé ou une erreur est survenue",
    "❌ No valid subdirectories found. Select the parent folder that contains station sub-folders.":
        "❌ Aucun sous-dossier valide trouvé. Sélectionnez le dossier parent "
        "qui contient les sous-dossiers des stations.",
    "❌ No processable folders found. Check your directory structure.":
        "❌ Aucun dossier exploitable trouvé. Vérifiez la structure de vos dossiers.",
    "Unexpected error: {error}": "Erreur inattendue : {error}",
    "🔄 Processing: {name}": "🔄 Traitement : {name}",
    "🔄 Station: {name}": "🔄 Station : {name}",
    "⚠️  Skipping '{name}': no media found": "⚠️  « {name} » ignoré : aucun média trouvé",
    "❌ Error in {station}: {error}": "❌ Erreur dans {station} : {error}",
    "Processing video: {name}": "Traitement de la vidéo : {name}",
    "No frames extracted.": "Aucune image extraite.",
    "Running inference on {count} frames…": "Inférence sur {count} images…",
    "🎉 Video processed.": "🎉 Vidéo traitée.",

    # Bounding box editing
    "This detection file uses an old format and cannot be edited.":
        "Ce fichier de détection utilise un ancien format et ne peut pas être modifié.",
    "New bounding box": "Nouvelle boîte englobante",
    "Species:": "Espèce :",
    "Estimate distance": "Estimer la distance",
    "Add the box, then estimate its distance with the station's reference points":
        "Ajouter la boîte, puis estimer sa distance avec les points de référence de la station",
    "A distance estimation is already running.": "Une estimation de distance est déjà en cours.",
    "Distance of the new box: {distance} m ({method})": "Distance de la nouvelle boîte : {distance} m ({method})",
    "No distance for the new box: {method}": "Pas de distance pour la nouvelle boîte : {method}",
    "Box added: {species}": "Boîte ajoutée : {species}",
    "Box deleted: {species}": "Boîte supprimée : {species}",

    # Distance estimation
    "No FOV configured": "Aucun champ de vision configuré",
    "No Field-Of-View data is set for any station.\n\n"
    "Distance will be estimated as raw line-of-sight depth (no angular correction).\n\n"
    "To improve accuracy, open Inference Parameters → Set Field Of View per Station.":
        "Aucun champ de vision n'est défini pour les stations.\n\n"
        "La distance sera estimée à partir de la profondeur brute (sans correction angulaire).\n\n"
        "Pour plus de précision, ouvrez Paramètres d'inférence → Définir le champ de vision.",
    "Distance estimation failed": "L'estimation de distance a échoué",
    "Depth model '{name}' not found. Install it via the Extension Manager.":
        "Modèle de profondeur « {name} » introuvable. Installez-le depuis le gestionnaire d'extensions.",
    "Distance estimation: loading depth model…": "Estimation de distance : chargement du modèle de profondeur…",
    "Distance estimation: running…": "Estimation de distance : en cours…",
    "No detections.json found for distance estimation.":
        "Aucun fichier detections.json trouvé pour l'estimation de distance.",
    "⚠️ No FOV match for station '{station}' — raw depth used.":
        "⚠️ Aucun champ de vision pour la station « {station} » : profondeur brute utilisée.",
    "Distance estimation: {pct}% for {station}": "Estimation de distance : {pct} % pour {station}",
    "Distance estimation complete ✅": "Estimation de distance terminée ✅",
    "Distance estimation error: {error}": "Erreur d'estimation de distance : {error}",
    "Downloading model: {done:.0f}/{total:.0f} MB  {pct}%":
        "Téléchargement du modèle : {done:.0f}/{total:.0f} Mo  {pct} %",
    "Downloading depth model (first time only)…":
        "Téléchargement du modèle de profondeur (première fois uniquement)…",

    # Message boxes
    "Error": "Erreur",
    "Choose a directory that contains images": "Choisissez un dossier contenant des images",
    "Missed directory": "Dossier manquant",
    "Choose an image, directory that contains images, or import a detection/classification file.":
        "Choisissez une image, un dossier contenant des images, "
        "ou importez un fichier de détection/classification.",
    "Missed path": "Chemin manquant",
    "Successful": "Succès",
    "No GPS info found": "Aucune information GPS trouvée",
    "Empty metadata": "Métadonnées vides",
    "No model installed. Add one!": "Aucun modèle installé. Ajoutez-en un !",
    "No model": "Aucun modèle",
    "The edit is invalid. Check and try again": "La modification n'est pas valide. Vérifiez et réessayez.",
    "Invalid edit": "Modification non valide",

    # Inference parameters
    "Detection": "Détection",
    "Classification": "Classification",
    "Image size:": "Taille d'image :",
    "Confidence threshold:": "Seuil de confiance :",
    "Maximum detection:": "Détections maximum :",
    "Classes of interest:": "Classes d'intérêt :",
    "Process video": "Traiter les vidéos",
    "When checked, video files will be processed alongside images.":
        "Si coché, les vidéos seront traitées en même temps que les images.",
    "Frame stride:": "Intervalle d'images :",
    "Half-precision": "Demi-précision",
    "Run on main directory": "Exécuter sur le dossier principal",
    "Device:": "Périphérique :",
    "Task:": "Tâche :",
    "Model:": "Modèle :",
    "Distance estimation": "Estimation de distance",
    "Estimate": "Estimer",
    "Depth model:": "Modèle de profondeur :",
    "Set Field Of View": "Définir le champ de vision",
    "No models installed": "Aucun modèle installé",
    "No depth models installed": "Aucun modèle de profondeur installé",
    "Field Of View per Station": "Champ de vision par station",
    "Station": "Station",
    "FOV (°)": "Champ de vision (°)",
    "Add": "Ajouter",
    "Remove": "Supprimer",
    "Upload CSV": "Importer un CSV",
    "CSV with one row per station.": "CSV avec une ligne par station.",
    "Open CSV": "Ouvrir un CSV",
    "CSV files (*.csv *.txt)": "Fichiers CSV (*.csv *.txt)",
    "CSV imported": "CSV importé",
    "{count} station(s) loaded.": "{count} station(s) chargée(s).",
    "Nothing imported": "Rien n'a été importé",
    "No rows were found.\n\nExpected columns: station, fov  "
    "(or any two columns: first = station, second = FOV).":
        "Aucune ligne trouvée.\n\nColonnes attendues : station, fov  "
        "(ou deux colonnes quelconques : la première = station, la seconde = champ de vision).",
    "Could not read CSV:\n{error}": "Impossible de lire le CSV :\n{error}",

    # Tags dialog
    "Tag Title": "Titre de l'étiquette",
    "Data Type": "Type de données",
    "Predefined Values (comma-separated)": "Valeurs prédéfinies (séparées par des virgules)",
    "Add Tag": "Ajouter une étiquette",
    "Remove Selected": "Supprimer la sélection",
    "Save": "Enregistrer",

    # Extensions dialog
    "Model Extensions": "Extensions de modèles",
    "Search models by name, region, author, task or species…":
        "Rechercher un modèle par nom, région, auteur, tâche ou espèce…",
    "Activity log …": "Journal d'activité …",
    "Fetching registry …": "Récupération du registre …",
    "Available": "Disponibles",
    "⚠  Could not reach registry: {error}": "⚠  Impossible d'accéder au registre : {error}",
    "No models found in registry.": "Aucun modèle trouvé dans le registre.",
    "{shown} of {total} model(s) match.": "{shown} modèle(s) sur {total} correspond(ent).",
    "{total} model(s) available.": "{total} modèle(s) disponible(s).",
    "{size} MB": "{size} Mo",
    "by {author}": "par {author}",
    "License: {license}": "Licence : {license}",
    "Citation": "Citation",
    "Info page": "Page d'information",
    "Classes: {classes}": "Classes : {classes}",
    "Installed ✓": "Installé ✓",
    "Download": "Télécharger",
    " Downloading …": " Téléchargement …",
    "{done:.1f} / {total:.1f} MB  ({percent}%)": "{done:.1f} / {total:.1f} Mo  ({percent} %)",
    "{done:.1f} MB …": "{done:.1f} Mo …",
    "Installed": "Installés",
    "Installed ({count})": "Installés ({count})",
    "Delete selected": "Supprimer la sélection",
    "  [bundled]": "  [intégrée]",
    "Bundled extension": "Extension intégrée",
    "This extension is bundled with the app and cannot be removed.":
        "Cette extension est intégrée à l'application et ne peut pas être supprimée.",
    "Delete extension": "Supprimer l'extension",
    "Remove '{name}' and all its files from disk?\nThis cannot be undone.":
        "Supprimer « {name} » et tous ses fichiers du disque ?\nCette action est irréversible.",
    "Removed {name}.": "{name} supprimé.",
    "Could not remove {name} — directory not found.": "Impossible de supprimer {name} : dossier introuvable.",
    "Publish a Model Extension": "Publier une extension de modèle",
    "Close": "Fermer",
    # Interface refresh (tags, field of view, media controls)
    "Activity log": "Journal d'activité",
    "Back 10 s": "Reculer de 10 s",
    "Forward 10 s": "Avancer de 10 s",
    "Previous media": "Média précédent",
    "Next media": "Média suivant",
    "Each tag becomes a column in the report and a field in the Custom Tags panel. Add predefined values to pick from a list; leave them empty to type freely.":
        "Chaque étiquette devient une colonne du rapport et un champ du panneau Étiquettes personnalisées. "
        "Ajoutez des valeurs prédéfinies pour choisir dans une liste ; laissez vide pour une saisie libre.",
    "Tag name": "Nom de l'étiquette",
    "Data type": "Type de données",
    "Predefined values (optional)": "Valeurs prédéfinies (facultatif)",
    "No tags yet. Click “Add tag” to create one.":
        "Aucune étiquette. Cliquez sur « Ajouter une étiquette » pour en créer une.",
    "Add tag": "Ajouter une étiquette",
    "e.g. Age": "ex. Âge",
    "e.g. Adult, Juvenile": "ex. Adulte, Juvénile",
    "Text": "Texte",
    "Decimal number": "Nombre décimal",
    "Whole number": "Nombre entier",
    "Date": "Date",
    "Yes / No": "Oui / Non",
    "Enter each station's folder name and its camera's horizontal field of view in degrees. A single row applies to every station.":
        "Indiquez le nom du dossier de chaque station et le champ de vision horizontal de sa caméra en degrés."
        " Une seule ligne s'applique à toutes les stations.",
    "No stations yet. Click “Add station”, or import a CSV file with one row per station (columns: station, fov).":
        "Aucune station. Cliquez sur « Ajouter une station » ou importez un fichier CSV "
        "avec une ligne par station (colonnes : station, fov).",
    "Add station": "Ajouter une station",
    "Import CSV": "Importer un CSV",
    "Station folder name, e.g. CAM01": "Nom du dossier de la station, ex. CAM01",
    "e.g. 55": "ex. 55",
    # Distance calibration and temperature extraction
    'Distance estimation':
        'Estimation de distance',
    'How distances are estimated':
        'Comment les distances sont estimées',
    'Stations':
        'Stations',
    'Country':
        'Pays',
    'e.g. Benin':
        'ex. Bénin',
    'Species models with a country list (SpeciesNet) keep only the species found there':
        "Les modèles d'espèces qui ont une liste de pays (SpeciesNet) ne gardent que les espèces présentes",
    'Stations: field of view and reference points':
        'Champ de vision et points de référence',
    'Reference points':
        'Points de référence',
    '{count} point(s)':
        '{count} point(s)',
    'Set points…':
        'Définir les points…',
    'Enter the station name first.':
        "Saisissez d'abord le nom de la station.",
    "Enter each station's folder name and its camera's horizontal field of view in degrees. A single row applies to every station. Reference points (3 or more objects at measured distances) calibrate the depth model and make distances much more accurate.":
        "Indiquez le nom du dossier de chaque station et le champ de vision horizontal de sa caméra en degrés. Une seule ligne s'applique à toutes les stations. Les points de référence (3 objets ou plus à des distances mesurées) calibrent le modèle de profondeur et rendent les distances beaucoup plus précises.",
    "<p>Declas estimates each animal's distance from the camera with a monocular depth model, following the reference-point calibration of Shahabaz et al. (2026).</p><p>With reference points (3 or more static objects at measured distances, per station), every image is calibrated and distances are reliable: about 12% median error in the paper. Without them the model's raw output is used and can be far off; such distances are marked <i>uncalibrated</i> in the report.</p><p>Setting the camera's field of view converts depth into the true straight-line distance, including for animals near the edges of the image.</p>":
        "<p>Declas estime la distance de chaque animal à la caméra avec un modèle de profondeur monoculaire, selon la calibration par points de référence de Shahabaz et al. (2026).</p><p>Avec des points de référence (3 objets fixes ou plus à des distances mesurées, par station), chaque image est calibrée et les distances sont fiables : environ 12 % d'erreur médiane dans l'article. Sans eux, la sortie brute du modèle est utilisée et peut être très éloignée ; ces distances sont marquées <i>uncalibrated</i> dans le rapport.</p><p>Le champ de vision de la caméra permet de convertir la profondeur en vraie distance en ligne droite, y compris pour les animaux près des bords de l'image.</p>",
    "⚠️ No reference points for station '{station}': the relative depth model needs them, distances skipped.":
        '⚠️ Aucun point de référence pour la station « {station} » : le modèle de profondeur relative en a besoin, distances ignorées.',
    'No field of view or reference points are set for any station.\n\nDistances will be the depth model\'s raw output and can be far off (marked "uncalibrated" in the report).\n\nTo improve accuracy, open Inference parameters → Stations.':
        "Aucun champ de vision ni point de référence n'est défini pour les stations.\n\nLes distances seront la sortie brute du modèle de profondeur et peuvent être très éloignées (marquées « uncalibrated » dans le rapport).\n\nPour plus de précision, ouvrez Paramètres d'inférence → Stations.",
    'Choose an image of this station':
        'Choisissez une image de cette station',
    'Reference points: {station}':
        'Points de référence : {station}',
    'Click static objects whose distance from the camera you measured, and enter that distance.  More points give a steadier fit':
        "Cliquez sur des objets fixes dont vous avez mesuré la distance à la caméra, puis saisissez cette distance.  Plus il y a de points, plus l'ajustement est stable",
    'Choose image…':
        'Choisir une image…',
    'Remove selected':
        'Supprimer la sélection',
    'Reference point':
        'Point de référence',
    'Measured distance from the camera (m):':
        'Distance mesurée depuis la caméra (m) :',
    '{count} point(s). At least 3 are needed for calibration.':
        '{count} point(s). Il en faut au moins 3 pour la calibration.',
    '{count} points.':
        '{count} points.',
    'Extract temperature':
        'Extraire la température',
    'Extract temperature from the image info strip':
        "Extraire la température du bandeau d'information",
    'Reads the temperature printed on each image. The text reader models are downloaded the first time.':
        "Lit la température imprimée sur chaque image. Les modèles de lecture de texte sont téléchargés la première fois.",
    'Reading the temperature on each image…':
        'Lecture de la température sur chaque image…',
    'Temperature read on {read} of {total} media.':
        'Température lue sur {read} média(s) sur {total}.',
    'Temperature extraction cancelled. ':
        'Extraction de la température annulée. ',
    'Temperature extraction error: {error}':
        "Erreur d'extraction de la température : {error}",
    'The text reader extension is missing from this installation.':
        "L'extension de lecture de texte est absente de cette installation.",
    'Reading the temperature needs the text reader models (about {size} MB, downloaded once). Download them now?':
        'La lecture de la température nécessite les modèles de lecture de texte (environ {size} Mo, téléchargés une seule fois). Les télécharger maintenant ?',
    'Downloading the text reader models…':
        'Téléchargement des modèles de lecture de texte…',
    'The download did not complete.':
        "Le téléchargement n'a pas abouti.",
    'Info strip: {camera}':
        "Bandeau d'information : {camera}",
    'Declas could not find the band of printed text (date, time, temperature) on images from this camera. Drag a rectangle around it; it is saved and used for every image from this camera model.':
        "Declas n'a pas trouvé la bande de texte imprimé (date, heure, température) sur les images de cette caméra. Tracez un rectangle autour ; il est enregistré et utilisé pour toutes les images de ce modèle de caméra.",
    'The info strip was not found on {count} image(s) from camera "{camera}". Draw it once on one image so Declas can read these images?':
        "Le bandeau d'information est introuvable sur {count} image(s) de la caméra « {camera} ». Le tracer une fois sur une image pour que Declas puisse lire ces images ?",
    'Table built successfully. Saved as:':
        'Tableau construit. Enregistré sous :',
    "⚠️ No reference points for station '{station}': distances skipped.":
        '⚠️ Aucun point de référence pour la station « {station} » : distances ignorées.',
    'No reference points are set for any station, so no distance can be estimated.\n\nOpen Inference parameters → Stations, and mark 3 or more objects at measured distances per station.':
        "Aucun point de référence n'est défini pour les stations : aucune distance ne peut être estimée.\n\nOuvrez Paramètres d'inférence → Stations, et marquez 3 objets ou plus à des distances mesurées pour chaque station.",
    "<p>Declas estimates each animal's distance from the camera with a monocular depth model, following the reference-point calibration of Shahabaz et al. (2026).</p><p>Each station needs reference points: 3 or more static objects at measured distances. Every image is calibrated with them, giving about 12% median error in the paper. Stations without reference points get no distance, because the model's raw output can be far off.</p><p>Setting the camera's field of view converts depth into the true straight-line distance, including for animals near the edges of the image.</p>":
        "<p>Declas estime la distance de chaque animal à la caméra avec un modèle de profondeur monoculaire, selon la calibration par points de référence de Shahabaz et al. (2026).</p><p>Chaque station a besoin de points de référence : 3 objets fixes ou plus à des distances mesurées. Chaque image est calibrée avec eux, soit environ 12 % d'erreur médiane dans l'article. Les stations sans points de référence n'ont pas de distance, car la sortie brute du modèle peut être très éloignée.</p><p>Le champ de vision de la caméra permet de convertir la profondeur en vraie distance en ligne droite, y compris pour les animaux près des bords de l'image.</p>",
    "Enter each station's folder name and its camera's horizontal field of view in degrees (see the camera manual, often 40–60°). A single row applies to every station. Reference points (3 or more objects at measured distances) are required: each station's images are calibrated with them.":
        "Indiquez le nom du dossier de chaque station et le champ de vision horizontal de sa caméra en degrés (voir le manuel de la caméra, souvent 40–60°). Une seule ligne s'applique à toutes les stations. Les points de référence (3 objets ou plus à des distances mesurées) sont obligatoires : les images de chaque station sont calibrées avec eux.",
    "Enter each station's folder name and its camera's horizontal field of view in degrees. A single row applies to every station. Reference points (3 or more objects at measured distances) are required: each station's images are calibrated with them.":
        "Indiquez le nom du dossier de chaque station et le champ de vision horizontal de sa caméra en degrés. Une seule ligne s'applique à toutes les stations. Les points de référence (3 objets ou plus à des distances mesurées) sont obligatoires : les images de chaque station sont calibrées avec eux.",
    'Temperature (°C)': 'Température (°C)',

    # Undo / Redo and Batch change
    "Undo": "Annuler",
    "Redo": "Rétablir",
    "Undone": "Annulé",
    "Redone": "Rétabli",
    "Edit species": "Modifier l'espèce",
    "Edit temperature": "Modifier la température",
    "Edit tags": "Modifier les étiquettes",
    "Batch change": "Modification groupée",
    "Batch change ({n})": "Modification groupée ({n})",
    "Batch change ({n} images)": "Modification groupée ({n} images)",
    "Copy this image's corrections to the images selected with Ctrl+click or Shift+click":
        "Copier les corrections de cette image vers les images sélectionnées avec Ctrl+clic ou Maj+clic",
    "Copy the corrections of {name} to {n} selected images.":
        "Copier les corrections de {name} vers {n} images sélectionnées.",
    "Species and counts": "Espèces et effectifs",
    "Custom tags": "Étiquettes personnalisées",
    "Hand-drawn boxes ({n})": "Cadres dessinés à la main ({n})",
    "Useful for a fixed camera, where the animal stays in the same place":
        "Utile pour une caméra fixe, où l'animal reste au même endroit",
    "Temperature": "Température",
    "Batch change applied to {n} images. Undo with Ctrl+Z.":
        "Modification groupée appliquée à {n} images. Annulez avec Ctrl+Z.",
    "Batch change applied to 1 image. Undo with Ctrl+Z.":
        "Modification groupée appliquée à 1 image. Annulez avec Ctrl+Z.",
    "Batch change (1 image)": "Modification groupée (1 image)",
    "Copy the corrections of {name} to the selected image.":
        "Copier les corrections de {name} vers l'image sélectionnée.",

    # Help menu and version check
    "Help": "Aide",
    "Documentation": "Documentation",
    "Donate to Declas": "Faire un don à Declas",
    "Check Declas Version": "Vérifier la version de Declas",
    "About Declas": "À propos de Declas",
    "New version available": "Nouvelle version disponible",
    "Declas {latest} is available. You are using version {current}.":
        "Declas {latest} est disponible. Vous utilisez la version {current}.",
    "Install": "Installer",
    "You are using the latest version of Declas ({current}).":
        "Vous utilisez la dernière version de Declas ({current}).",
    "The Declas website could not be reached. Check your internet connection and try again.":
        "Le site de Declas est injoignable. Vérifiez votre connexion internet et réessayez.",
    "<h3>Declas {version}</h3>"
    "<p>Free, open-source software that detects animals and identifies species "
    "in camera trap images and videos with AI, on your own computer.</p>"
    "<p>Released under the MIT License.</p>"
    "<p><a href='{site}'>Website</a> &nbsp;|&nbsp; <a href='{docs}'>Documentation</a>"
    " &nbsp;|&nbsp; <a href='{cite}'>How to cite</a></p>":
        "<h3>Declas {version}</h3>"
        "<p>Logiciel libre qui détecte et identifie la faune dans les images et vidéos "
        "de pièges photographiques grâce à l’IA, sur votre propre ordinateur.</p>"
        "<p>Publié sous licence MIT.</p>"
        "<p><a href='{site}'>Site web</a> &nbsp;|&nbsp; <a href='{docs}'>Documentation</a>"
        " &nbsp;|&nbsp; <a href='{cite}'>Comment citer</a></p>",
    'A run is in progress. Build the table when it has finished.':
        'Un traitement est en cours. Construisez le tableau quand il sera terminé.',
    'Fast detection':
        'Détection rapide',
    'A run is in progress. Stop it and close Declas? The next run continues where it stopped.':
        "Un traitement est en cours. L'arrêter et fermer Declas ? Le prochain traitement reprendra là où il s'est arrêté.",
    '{folder}: continuing, {done} of {total} images were already done':
        '{folder} : reprise, {done} images sur {total} étaient déjà traitées',
    'Find the animals with MegaDetector 6b instead of MegaDetector 5: faster, but may miss small or distant animals':
        "Trouver les animaux avec MegaDetector 6b au lieu de MegaDetector 5 : plus rapide, mais peut manquer de petits animaux ou des animaux éloignés",
    'Install MegaDetector 6b in Models › Extensions first':
        "Installez d'abord MegaDetector 6b dans Modèles › Extensions",
    "⚠️ Station '{station}': the reference points were set on an image of another shape (photo or video). Set them on one of these images.":
        "⚠️ Station « {station} » : les points de référence ont été placés sur une image d'un autre format (photo ou vidéo). Placez-les sur une de ces images.",
    'Images or videos':
        'Images ou vidéos',
    'No image could be read from this video.':
        "Aucune image n'a pu être lue dans cette vidéo.",
    '{video}: frame {done} of {total}':
        '{video} : image {done} sur {total}',
    '{folder}: image {done} of {total}':
        '{folder} : image {done} sur {total}',
    # Validate menu
    'Validate':
        'Valider',
    'Continue reviewing':
        'Continuer la vérification',
    'Results':
        'Résultats',
    'Folder to validate':
        'Dossier à valider',
    'No analysed images in this folder. Run detection or classification first.':
        "Aucune image analysée dans ce dossier. Lancez d'abord la détection ou la classification.",
    'No validation set in this folder yet. Use Validate › New validation set.':
        "Pas encore d'échantillon de validation dans ce dossier. Utilisez Valider › Nouvel échantillon de validation.",
    'This folder already has a validation set. Start a new one? The current one is kept as a backup file.':
        "Ce dossier a déjà un échantillon de validation. En commencer un nouveau ? L'actuel est conservé dans un fichier de sauvegarde.",
    'New validation set':
        'Nouvel échantillon de validation',
    '{n} images give ±5% (95% confidence).':
        '{n} images donnent ±5 % (confiance de 95 %).',
    'Also review the least confident predictions':
        'Vérifier aussi les prédictions les moins sûres',
    'Also review images so each predicted label has at least 5':
        'Vérifier aussi des images pour que chaque étiquette prédite en ait au moins 5',
    "Hide the AI's answer while reviewing":
        "Masquer la réponse de l'IA pendant la vérification",
    'Random sample:':
        'Échantillon aléatoire :',
    'Extra images:':
        'Images supplémentaires :',
    'Reviewer:':
        'Vérificateur :',
    'Create and start reviewing':
        'Créer et commencer la vérification',
    'Remove this label':
        'Retirer cette étiquette',
    'Validation review':
        'Vérification de validation',
    'Add another label':
        'Ajouter une étiquette',
    'Empty':
        'Vide',
    'Unsure':
        'Incertain',
    'Skip':
        'Passer',
    'Back':
        'Précédente',
    'Save and next':
        'Enregistrer et suivante',
    'Image {i} of {n}':
        'Image {i} sur {n}',
    'AI: {labels}':
        'IA : {labels}',
    'Image not found:\n{path}':
        'Image introuvable :\n{path}',
    'Choose a label, or press Empty if there is no animal.':
        "Choisissez une étiquette, ou appuyez sur Vide s'il n'y a pas d'animal.",
    'All images are reviewed. The results open next.':
        "Toutes les images sont vérifiées. Les résultats vont s'ouvrir.",
    'Confidence threshold':
        'Seuil de confiance',
    'Precision':
        'Précision',
    'Recall':
        'Rappel',
    'Validation results':
        'Résultats de la validation',
    'Use recommended':
        'Utiliser le seuil recommandé',
    'Predictions of:':
        'Prédictions de :',
    'Recommended: {t}':
        'Recommandé : {t}',
    'Raising the threshold removes less confident predictions: precision usually rises and recall falls. The dashed line marks the recommended threshold (best F1), the solid line the one shown.':
        'Relever le seuil retire les prédictions les moins sûres : la précision augmente en général et le rappel baisse. La ligne en tirets marque le seuil recommandé (meilleur F1), la ligne pleine celui affiché.',
    'By label':
        'Par étiquette',
    'Confusion':
        'Confusion',
    'Counts':
        'Effectifs',
    'Threshold':
        'Seuil',
    'Run another installed model on the reviewed images and compare it with the same answers':
        'Lancer un autre modèle installé sur les images vérifiées et le comparer aux mêmes réponses',
    'The AI results saved in this folder':
        "Les résultats de l'IA enregistrés dans ce dossier",
    'Compared: {model}':
        'Comparé : {model}',
    'animal, person or vehicle':
        'animal, personne ou véhicule',
    'species':
        'espèce',
    'No reviewed image from the random sample yet.':
        "Aucune image de l'échantillon aléatoire n'est encore vérifiée.",
    'Based on <b>{n}</b> reviewed images of the random sample, compared at the level of <b>{level}</b>. {extra} extra images were reviewed but are not counted.<br>Overall precision <b>{p}</b> &nbsp;|&nbsp; recall <b>{r}</b> &nbsp;|&nbsp; F1 <b>{f}</b> &nbsp;|&nbsp; images entirely right <b>{exact}</b>':
        "D'après <b>{n}</b> images vérifiées de l'échantillon aléatoire, comparées au niveau <b>{level}</b>. {extra} images supplémentaires ont été vérifiées mais ne sont pas comptées.<br>Précision globale <b>{p}</b> &nbsp;|&nbsp; rappel <b>{r}</b> &nbsp;|&nbsp; F1 <b>{f}</b> &nbsp;|&nbsp; images entièrement justes <b>{exact}</b>",
    'Label':
        'Étiquette',
    'In the review':
        'Dans la vérification',
    'Predicted':
        'Prédites',
    'Precision (95% CI)':
        'Précision (IC 95 %)',
    'Recall (95% CI)':
        'Rappel (IC 95 %)',
    '(not in the model)':
        '(absente du modèle)',
    'AI: {label}':
        'IA : {label}',
    'Review: {label}':
        'Vérif. : {label}',
    'Rows: what the reviewer saw. Columns: what the AI said. Bold cells are right. {n} images with one label on each side are shown; {left} images with several labels are left out of this table (they still count in the other figures).':
        "Lignes : ce que le vérificateur a vu. Colonnes : ce que l'IA a dit. Les cases en gras sont justes. {n} images avec une seule étiquette de chaque côté sont affichées ; {left} images à plusieurs étiquettes sont exclues de ce tableau (elles comptent dans les autres chiffres).",
    'On the {n} images where the AI found exactly the right labels, it gave the right number of animals on {exact}. The mean difference was {mae} animals per image.':
        "Sur les {n} images où l'IA a trouvé exactement les bonnes étiquettes, elle a donné le bon nombre d'animaux dans {exact} des cas. L'écart moyen était de {mae} animaux par image.",
    'No image yet where the AI found exactly the right labels.':
        "Pas encore d'image où l'IA a trouvé exactement les bonnes étiquettes.",
    'Compare another model':
        'Comparer un autre modèle',
    'No other model is installed. Add one in Models › Extensions.':
        "Aucun autre modèle n'est installé. Ajoutez-en un dans Modèles › Extensions.",
    'Model to run on the reviewed images:':
        'Modèle à lancer sur les images vérifiées :',
    'Running {model} on {n} images':
        '{model} en cours sur {n} images',
    'The model could not run: {error}':
        "Le modèle n'a pas pu s'exécuter : {error}",
}


def tr(text: str) -> str:
    if LANGUAGE == "fr":
        return FRENCH.get(text, text)
    return text


def translate_ui(root: QWidget) -> None:
    """Translate the static texts of *root* and every widget and action inside it.

    Only texts found in the dictionary change, so user data shown in labels is safe.
    Combo box items are left alone: several store their text as a saved value.
    """
    if LANGUAGE == "en":
        return
    for w in [root] + root.findChildren(QWidget):
        if w.isWindow() and w.windowTitle():
            w.setWindowTitle(tr(w.windowTitle()))
        if w.toolTip():
            w.setToolTip(tr(w.toolTip()))
        if isinstance(w, (QAbstractButton, QLabel)) and w.text():
            w.setText(tr(w.text()))
        if isinstance(w, (QLineEdit, QTextEdit, QPlainTextEdit)) and w.placeholderText():
            w.setPlaceholderText(tr(w.placeholderText()))
        if isinstance(w, QGroupBox):
            w.setTitle(tr(w.title()))
        if isinstance(w, QMenu):
            w.setTitle(tr(w.title()))
        if isinstance(w, QTabWidget):
            for i in range(w.count()):
                w.setTabText(i, tr(w.tabText(i)))
        if isinstance(w, QTableWidget):
            for i in range(w.columnCount()):
                item = w.horizontalHeaderItem(i)
                if item:
                    item.setText(tr(item.text()))
    for action in root.findChildren(QAction):
        tip_is_text = action.toolTip() == action.text()
        action.setText(tr(action.text()))
        action.setIconText(tr(action.iconText()))
        if not tip_is_text:
            action.setToolTip(tr(action.toolTip()))
