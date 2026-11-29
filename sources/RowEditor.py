from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QGridLayout, QLabel, QScrollArea,
                             QToolButton, QFrame)

import theme
from i18n import tr


class RowEditor(QFrame):
    """A list of input rows under column headings, each row with its own delete button.

    columns: [(heading, stretch)] with stretch 0 for a fixed-width column.
    make_row(values) returns one widget per column for a new row.
    """

    def __init__(self, columns, make_row, empty_text, parent=None):
        super().__init__(parent)
        self.setProperty("card", True)
        self.columns = columns
        self.make_row = make_row
        self.rows = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 8, 10)
        outer.setSpacing(6)

        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(8)
        self.grid.setVerticalSpacing(8)
        for col, (heading, stretch) in enumerate(columns):
            label = QLabel(tr(heading))
            label.setProperty("columnHeader", True)
            self.grid.addWidget(label, 0, col)
            self.grid.setColumnStretch(col, stretch)
        self.grid.setColumnMinimumWidth(len(columns), 30)

        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 4, 0)
        body_layout.addLayout(self.grid)
        self.empty_label = QLabel(empty_text)
        self.empty_label.setProperty("hint", True)
        self.empty_label.setAlignment(Qt.AlignCenter)
        self.empty_label.setWordWrap(True)
        body_layout.addWidget(self.empty_label)
        body_layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(body)
        outer.addWidget(scroll)
        self.update_empty_state()

    def add_row(self, *values):
        widgets = self.make_row(*values)
        delete = QToolButton()
        delete.setIcon(theme.icon("delete"))
        delete.setProperty("rowDelete", True)
        delete.setToolTip(tr("Remove this entry"))
        row = widgets + [delete]
        delete.clicked.connect(lambda: self.remove_row(row))
        self.rows.append(row)
        self.relayout()
        widgets[0].setFocus()
        return widgets

    def remove_row(self, row):
        self.rows.remove(row)
        for w in row:
            self.grid.removeWidget(w)
            w.deleteLater()
        self.relayout()

    def relayout(self):
        # Re-place every row so no gap is left where a row was deleted
        for row in self.rows:
            for w in row:
                self.grid.removeWidget(w)
        for r, row in enumerate(self.rows, start=1):
            for c, w in enumerate(row):
                self.grid.addWidget(w, r, c)
        self.update_empty_state()

    def update_empty_state(self):
        self.empty_label.setVisible(not self.rows)
        for c in range(len(self.columns)):
            self.grid.itemAtPosition(0, c).widget().setVisible(bool(self.rows))

    def values(self):
        """Widgets of each row (without the delete button)."""
        return [row[:-1] for row in self.rows]
