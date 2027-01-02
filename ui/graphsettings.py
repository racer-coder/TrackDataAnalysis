
# Copyright 2027, Scott Smith.  MIT License (see LICENSE).

"""Settings shared by the graphs that summarize a range of data (histogram, scatter)."""

import math

from PySide6 import QtGui
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QMenu,
    QRadioButton,
    QVBoxLayout,
)

from . import widgets


class GraphSettingsWidget(widgets.MouseHelperWidget):
    """Base class for components with a data range, and settings in the context menu."""

    # Which part of the log to include: {saved name: label}
    DATA_RANGES = {
        'zoom': 'Zoomed window',
        'lap': 'Full lap',
        'session': 'Full session',
    }

    def __init__(self, data_view, state=None):
        super().__init__()
        self.data_view = data_view
        self.data_range = state.get('data_range', 'lap') if state else 'lap'
        self.menu_updaters = [] # functions that make the menu match the current settings

    def _settings_changed(self):
        for updater in self.menu_updaters:
            updater()
        self.update()

    def _change_setting(self, attr, value):
        setattr(self, attr, value)
        self._settings_changed()

    def _add_properties_action(self, callback):
        """Add the properties dialog to the context menu, followed by a separator."""
        properties = QtGui.QAction('Properties...', self)
        properties.triggered.connect(callback)
        self.addAction(properties)
        separator = QtGui.QAction(self)
        separator.setSeparator(True)
        self.addAction(separator)

    def _add_choice_menu(self, title, attr, choices): # choices is {value: label}
        """Add a submenu to the context menu, to pick the value of a setting."""
        menu = QMenu(title, self)
        group = QtGui.QActionGroup(menu)
        actions = {}
        for value, label in choices.items():
            action = QtGui.QAction(label, group)
            action.setCheckable(True)
            action.triggered.connect(lambda _, value=value: self._change_setting(attr, value))
            menu.addAction(action)
            actions[value] = action
        self.addAction(menu.menuAction())
        self.menu_updaters.append(lambda: actions[getattr(self, attr)].setChecked(True))

    def _add_switch_action(self, title, attr, choices): # choices is {bool: label}
        """Add a context menu item that switches to the other value of a two way setting."""
        action = QtGui.QAction(self)
        action.triggered.connect(lambda: self._change_setting(attr, not getattr(self, attr)))
        self.addAction(action)
        self.menu_updaters.append(
            lambda: action.setText(f'Change {title} to {choices[not getattr(self, attr)]}'))

    def _add_check_action(self, title, attr):
        """Add a context menu checkbox for an on/off setting."""
        action = QtGui.QAction(title, self)
        action.setCheckable(True)
        action.triggered.connect(lambda checked: self._change_setting(attr, checked))
        self.addAction(action)
        self.menu_updaters.append(lambda: action.setChecked(getattr(self, attr)))

    def _time_range(self, lap):
        """Returns the (start, end) session time to include for the lap."""
        if self.data_range == 'session':
            return (-math.inf, math.inf)
        if self.data_range == 'lap':
            return (lap.start.time, lap.end.time)
        # Same window as the time/distance graphs, including the lap's offset
        dv = self.data_view
        start = dv.getTDValue(dv.zoom_window[0])
        return (dv.offMode2outTime(lap, start),
                dv.offMode2outTime(lap, start + dv.windowSize2Mode()))

    def _range_laps(self):
        """Returns the entries of get_laps() that have their own data in the data range."""
        laps = self.data_view.get_laps()
        if self.data_range == 'session':
            # Laps from the same log would all show the same data, so only keep the first of each.
            first_laps = {}
            for entry in laps:
                first_laps.setdefault(entry[0].log, entry)
            laps = list(first_laps.values())
        return laps


class PropertiesDialog(QDialog):
    """Dialog that calls apply() for each change, so the graph can show it immediately."""

    def __init__(self, title, apply):
        super().__init__()
        self.setWindowTitle(title)
        self.apply = apply
        self.main_layout = QVBoxLayout(self)

    def add_box(self, title):
        box = QGroupBox(title)
        self.main_layout.addWidget(box)
        return QFormLayout(box)

    def add_radios(self, form, title, choices, current, columns): # choices is {value: label}
        """Returns a function to get the selected value."""
        # Without explicit groups, all the radio buttons in a box are mutually exclusive.
        group = QButtonGroup(self)
        grid = QGridLayout()
        radios = {}
        for idx, (value, label) in enumerate(choices.items()):
            radio = QRadioButton(label)
            radio.setChecked(value == current)
            group.addButton(radio)
            grid.addWidget(radio, idx // columns, idx % columns)
            radios[value] = radio
        form.addRow(title, grid)
        group.buttonClicked.connect(lambda _: self.apply())
        return lambda: next(value for value, radio in radios.items() if radio.isChecked())

    def add_buttons(self):
        bbox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bbox.accepted.connect(self.accept)
        bbox.rejected.connect(self.reject)
        self.main_layout.addWidget(bbox)
