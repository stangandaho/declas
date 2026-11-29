from PyQt5.QtWidgets import QMessageBox, QLabel
from PyQt5.QtGui import QIcon
import os

from i18n import tr

#icon_file
# Set dialog icon
icon_file = os.path.normpath( os.path.join(os.path.dirname(__file__), 'icons', 'logo.png') )
icon_file = icon_file.replace("sources", "")

def general_error(error):
    msgBox = QMessageBox()
    msgBox.setIcon(QMessageBox.Critical)
    msgBox.setText(str(error))
    msgBox.setWindowTitle(tr("Error"))
    msgBox.setWindowIcon(QIcon(icon_file))
    msgBox.setStandardButtons(QMessageBox.Ok)
    msgBox.exec()


def missed_folder():
    msgBox = QMessageBox()
    msgBox.setIcon(QMessageBox.Critical)
    msgBox.setText(tr("Choose a directory that contains images"))
    msgBox.setWindowTitle(tr("Missed directory"))
    msgBox.setWindowIcon(QIcon(icon_file))
    msgBox.setStandardButtons(QMessageBox.Ok)
    msgBox.exec()

def missed_path():
    msgBox = QMessageBox()
    msgBox.setIcon(QMessageBox.Critical)
    msgBox.setText(tr("Choose an image, directory that contains images, or import a detection/classification file."))
    msgBox.setWindowTitle(tr("Missed path"))
    msgBox.setWindowIcon(QIcon(icon_file))
    msgBox.setStandardButtons(QMessageBox.Ok)
    msgBox.exec()

def success_table_build(message, detail=None):
    msgBox = QMessageBox()
    msgBox.setIcon(QMessageBox.Information)
    msgBox.setText(message)
    if detail:
        msgBox.setInformativeText(detail)   # e.g. a file path, kept on one line
        label = msgBox.findChild(QLabel, "qt_msgbox_informativelabel")
        if label:
            label.setWordWrap(False)
    msgBox.setWindowTitle(tr("Successful"))
    msgBox.setWindowIcon(QIcon(icon_file))
    msgBox.setStandardButtons(QMessageBox.Ok)
    msgBox.exec()

def unsuccess_table_build(message):
    msgBox = QMessageBox()
    msgBox.setIcon(QMessageBox.Critical)
    msgBox.setText(message)
    msgBox.setWindowTitle(tr("Error"))
    msgBox.setWindowIcon(QIcon(icon_file))
    msgBox.setStandardButtons(QMessageBox.Ok)
    msgBox.exec()

def missed_gps():
    msgBox = QMessageBox()
    msgBox.setIcon(QMessageBox.Warning)
    msgBox.setText(tr("No GPS info found"))
    msgBox.setWindowTitle(tr("Empty metadata"))
    msgBox.setWindowIcon(QIcon(icon_file))
    msgBox.setStandardButtons(QMessageBox.Ok)
    msgBox.exec()

def no_weight():
    msgBox = QMessageBox()
    msgBox.setIcon(QMessageBox.Warning)
    msgBox.setText(tr("No model installed. Add one!"))
    msgBox.setWindowTitle(tr("No model"))
    msgBox.setWindowIcon(QIcon(icon_file))
    msgBox.setStandardButtons(QMessageBox.Ok)
    msgBox.exec()

def invalid_edit():
    msgBox = QMessageBox()
    msgBox.setIcon(QMessageBox.Critical)
    msgBox.setText(tr("The edit is invalid. Check and try again"))
    msgBox.setWindowTitle(tr("Invalid edit"))
    msgBox.setWindowIcon(QIcon(icon_file))
    msgBox.setStandardButtons(QMessageBox.Ok)
    msgBox.exec()