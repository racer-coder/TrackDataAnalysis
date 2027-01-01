
# Copyright 2024, Scott Smith.  MIT License (see LICENSE).

"""Histogram chart: value distribution for selected channels."""

import bisect
import math

import numpy as np

from PySide6 import QtGui
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QMenu,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
)

from . import channels
from . import graphhelper
from . import state
from . import widgets


class Histogram(widgets.MouseHelperWidget):
    """Component showing histogram of channel data distribution."""

    DEFAULT_BINS = 30
    MAX_BINS = 200

    # What the Y axis shows: {saved name: (label, over distance?, percent?)}
    Y_UNITS = {
        'time_percent': ('Percent (s)', False, True),
        'time': ('Time (s)', False, False),
        'distance_percent': ('Percent (m)', True, True),
        'distance': ('Distance (m)', True, False),
    }

    # Which part of the log to include: {saved name: label}
    DATA_RANGES = {
        'zoom': 'Zoomed window',
        'lap': 'Full lap',
        'session': 'Full session',
    }

    # Two way choices: {setting: label}
    LINES_CHOICES = {False: 'Bars', True: 'Lines'} # use_lines
    SCALE_CHOICES = {False: 'Full range', True: 'Highest value'} # auto_scale

    def __init__(self, data_view, state=None):
        super().__init__()
        self.data_view = data_view
        # Channels in each graph.  The graphs are drawn side by side.
        groups = state.get('channels', []) if state else []
        if groups and isinstance(groups[0], str):
            groups = [groups] # Older workspaces have a single graph, stored as a list of channels
        self.channel_groups = [list(grp) for grp in groups]
        self.num_bins = state.get('num_bins', self.DEFAULT_BINS) if state else self.DEFAULT_BINS
        self.y_units = state.get('y_units', 'time_percent') if state else 'time_percent'
        self.data_range = state.get('data_range', 'lap') if state else 'lap'
        # Scale the Y axis to the highest bar, instead of the full range (100% or the total)
        self.auto_scale = bool(state and state.get('auto_scale', False))
        self.use_lines = bool(state and state.get('use_lines', False)) # instead of bars
        self.setMinimumSize(200, 100)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)

        properties = QtGui.QAction('Properties...', self)
        properties.triggered.connect(self.edit_properties)
        self.addAction(properties)
        separator = QtGui.QAction(self)
        separator.setSeparator(True)
        self.addAction(separator)
        self.menu_updaters = [] # functions that make the menu match the current settings
        self._add_choice_menu('Data range', 'data_range', self.DATA_RANGES)
        self._add_choice_menu('Y axis units', 'y_units', self._unit_labels())
        self._add_switch_action('Y axis scale', 'auto_scale', self.SCALE_CHOICES)
        self._add_switch_action('style', 'use_lines', self.LINES_CHOICES)
        self.cumulative = QtGui.QAction('Show cumulative total', self)
        self.cumulative.setCheckable(True)
        self.cumulative.setChecked(bool(state and state.get('cumulative', False)))
        self.cumulative.toggled.connect(self.toggle_cumulative)
        self.addAction(self.cumulative)
        self._settings_changed()
        data_view.values_change.connect(self.update)

        self.graph_mouse_helpers = []
        self.addMouseHelperTop(self.graph_mouse_helpers)
        self.channel_mouse_helpers = [] # takes priority over graph_mouse_helpers
        self.addMouseHelperTop(self.channel_mouse_helpers)
        self.setAcceptDrops(True) # for adding and rearranging channels
        self.drag_source = None # (graph index, channel) last clicked on
        self.drop_indicator = None # QRectF

    def _unit_labels(self):
        return {name: label for name, (label, _, _) in self.Y_UNITS.items()}

    def _settings_changed(self):
        for updater in self.menu_updaters:
            updater()
        self.update()

    def _change_setting(self, attr, value):
        setattr(self, attr, value)
        self._settings_changed()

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

    def save_state(self):
        return {
            'type': 'histogram',
            'base': self.parentWidget().save_state(),
            'channels': self.channel_groups,
            'num_bins': self.num_bins,
            'y_units': self.y_units,
            'data_range': self.data_range,
            'auto_scale': self.auto_scale,
            'use_lines': self.use_lines,
            'cumulative': self.cumulative.isChecked(),
        }

    def channels(self):
        return {ch for grp in self.channel_groups for ch in grp}

    def addChannel(self, ch):
        if ch in self.channels():
            groups = [[c for c in grp if c != ch] for grp in self.channel_groups]
            self.channel_groups = [grp for grp in groups if grp]
        else:
            self._add_to_matching_graph(ch)
        self.data_view.data_change.emit()
        self.update()

    def _add_to_matching_graph(self, ch):
        """Add to the first graph with the same units, or to a new one (always if Ctrl is held)."""
        dv = self.data_view
        if dv.ref_lap and not (QtGui.QGuiApplication.keyboardModifiers()
                               & Qt.KeyboardModifier.ControlModifier):
            units = dv.get_channel_prop(ch).units
            for grp in self.channel_groups:
                if dv.get_channel_prop(grp[0]).units == units:
                    grp.append(ch)
                    return
        self.channel_groups.append([ch])

    def _select_channel(self, abs_pos):
        self.drag_source = self.getLastMouseHelperData('channel')

    def _drag_channel(self, delta_pos, abs_pos, saved_state):
        if delta_pos.manhattanLength() >= QApplication.startDragDistance():
            channels.initiate_drag(self, self.data_view, self.drag_source[1])

    def dragEnterEvent(self, e):
        # Only take channels, so that log files can still be dropped on the main window.
        if e.source() is self or e.mimeData().text() in self.data_view.channel_properties:
            e.accept()
        else:
            e.ignore()

    def _set_drop_indicator(self, rect):
        if rect != self.drop_indicator:
            self.drop_indicator = rect
            self.update()

    def dragMoveEvent(self, e):
        self._set_drop_indicator(self.getEventMouseHelperData('drop_rect', e.position()))

    def dragLeaveEvent(self, e):
        self._set_drop_indicator(None)

    def dropEvent(self, e):
        self._set_drop_indicator(None)
        target = self.getEventMouseHelperData('drop_target', e.position())
        if target is None:
            return
        source = self.drag_source if e.source() is self else None
        self._move_channel(source, e.mimeData().text(), *target)
        e.accept()
        self.data_view.data_change.emit()
        self.update()

    def _move_channel(self, source, ch, graph_idx, channel_idx):
        """Put ch at channel_idx within a graph, or in a new graph at graph_idx if that's None.

        source is the (graph index, channel) to move, or None to add a channel."""
        groups = self.channel_groups
        if source:
            # Leave a placeholder, so that the target indices stay valid.
            groups[source[0]][groups[source[0]].index(ch)] = None
        if channel_idx is None:
            groups.insert(graph_idx, [ch])
        elif ch not in groups[graph_idx]:
            groups[graph_idx].insert(channel_idx, ch)
        groups = [[c for c in grp if c is not None] for grp in groups]
        self.channel_groups = [grp for grp in groups if grp]

    def updateCursor(self, old_cursor):
        pass

    def toggle_cumulative(self, flag):
        self.update()

    def edit_properties(self):
        dia = QDialog()
        dia.setWindowTitle('Histogram properties')
        layout = QVBoxLayout(dia)

        def add_box(title):
            box = QGroupBox(title)
            layout.addWidget(box)
            return QFormLayout(box)

        def add_radios(form, title, choices, current, columns): # choices is {value: label}
            # Without explicit groups, all the radio buttons in a box are mutually exclusive.
            group = QButtonGroup(dia)
            grid = QGridLayout()
            radios = {}
            for idx, (value, label) in enumerate(choices.items()):
                radio = QRadioButton(label)
                radio.setChecked(value == current)
                group.addButton(radio)
                grid.addWidget(radio, idx // columns, idx % columns)
                radios[value] = radio
            if title:
                form.addRow(title, grid)
            else:
                form.addRow(grid)
            group.buttonClicked.connect(lambda _: apply())
            return lambda: next(value for value, radio in radios.items() if radio.isChecked())

        box = add_box('Data')
        get_range = add_radios(box, 'Range', self.DATA_RANGES, self.data_range, 1)
        bins_spin = QSpinBox()
        bins_spin.setRange(1, self.MAX_BINS)
        bins_spin.setValue(self.num_bins)
        box.addRow('Number of bins', bins_spin)

        box = add_box('Y axis')
        get_units = add_radios(box, 'Units', self._unit_labels(), self.y_units, 2)
        get_scale = add_radios(box, 'Scale', self.SCALE_CHOICES, self.auto_scale, 2)

        box = add_box('Appearance')
        get_lines = add_radios(box, 'Style', self.LINES_CHOICES, self.use_lines, 2)
        cumulative_check = QCheckBox(self.cumulative.text())
        cumulative_check.setChecked(self.cumulative.isChecked())
        box.addRow(cumulative_check)

        bbox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bbox.accepted.connect(dia.accept)
        bbox.rejected.connect(dia.reject)
        layout.addWidget(bbox)

        # Apply changes as they are made, and put the old settings back on cancel.
        def apply():
            self.num_bins = bins_spin.value()
            self.data_range = get_range()
            self.y_units = get_units()
            self.auto_scale = get_scale()
            self.use_lines = get_lines()
            self.cumulative.setChecked(cumulative_check.isChecked())
            self._settings_changed()

        bins_spin.valueChanged.connect(apply)
        cumulative_check.toggled.connect(apply)

        old_settings = (self.num_bins, self.data_range, self.y_units, self.auto_scale,
                        self.use_lines)
        old_cumulative = self.cumulative.isChecked()
        if not dia.exec():
            (self.num_bins, self.data_range, self.y_units, self.auto_scale,
             self.use_lines) = old_settings
            self.cumulative.setChecked(old_cumulative)
            self._settings_changed()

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

    def _datasets(self, channel_list):
        _, over_distance, _ = self.Y_UNITS[self.y_units]
        laps = self.data_view.get_laps()
        if self.data_range == 'session':
            # Laps from the same log would all show the same data, so only keep the first of each.
            first_laps = {}
            for entry in laps:
                first_laps.setdefault(entry[0].log, entry)
            laps = list(first_laps.values())

        for ch in channel_list:
            for lap, color, idx in laps:
                data = self.data_view.get_channel_data(lap, ch)
                if idx == 1:
                    color = channels.colors[data.color]

                # Start with the sample in effect at the start of the range, even if it's older.
                start_time, end_time = self._time_range(lap)
                start_idx = max(bisect.bisect_right(data.timecodes, start_time) - 1, 0)
                end_idx = min(bisect.bisect_left(data.timecodes, end_time),
                              len(data.timecodes) - 1)

                if end_idx < start_idx:
                    continue

                # Weigh each sample by how much of the range it covers, in meters or seconds.
                if over_distance:
                    to_dist = lap.log.log.outTime2Dist
                    weights = np.diff(np.clip(data.distances[start_idx:end_idx+1],
                                              to_dist(start_time), to_dist(end_time)))
                else:
                    weights = np.diff(np.clip(data.timecodes[start_idx:end_idx+1],
                                              start_time, end_time)) / 1000. # ms -> s
                values = data.values[start_idx:end_idx]
                selector = np.isfinite(values)
                values = np.compress(selector, values)
                weights = np.compress(selector, weights)
                if len(values) == 0:
                    continue

                yield (ch, color, values, weights)


    def _paint_bars(self, ph, gh, bars):
        n_channels = len(bars)
        bar_spacing = gh.graph_area.width() / self.num_bins / max(1, n_channels)
        # Keep narrow bars visible, without shifting them away from their bin.
        bar_width = max(1, bar_spacing)

        for ci, (color, counts) in enumerate(bars):
            alpha_color, cumulative_color = (
                QtGui.QColor(color.red(), color.green(), color.blue(), alpha)
                for alpha in (192, 40))

            total = 0
            for bi, count in enumerate(counts):
                total += count
                bx = gh.graph_area.left() + (bi * n_channels + ci) * bar_spacing
                if total and self.cumulative.isChecked(): # behind the regular bar
                    ph.painter.fillRect(QRectF(QPointF(bx, gh.y_axis.calc(total)),
                                               QPointF(bx + bar_width, gh.graph_area.bottom())),
                                        cumulative_color)
                if count:
                    ph.painter.fillRect(QRectF(QPointF(bx, gh.y_axis.calc(count)),
                                               QPointF(bx + bar_width, gh.graph_area.bottom())),
                                        alpha_color)

    def _paint_lines(self, ph, gh, bars):
        # One point in the middle of each bin, extended flat to the edges of the graph.
        area = gh.graph_area
        xs = np.concatenate(([0], np.arange(self.num_bins) + .5, [self.num_bins]))
        xs = area.left() + xs * area.width() / self.num_bins

        ph.painter.save()
        ph.painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        for color, counts in bars[::-1]: # draw the first channel and lap on top
            pen = QtGui.QPen(color)
            lines = [(counts, [], 1.5)]
            if self.cumulative.isChecked():
                lines.append((np.cumsum(counts), [4, 6], 1.0))
            for heights, style, pen_width in lines:
                pen.setWidthF(pen_width * ph.scale)
                if style:
                    pen.setDashPattern(style)
                ph.painter.setPen(pen)
                ys = gh.y_axis.calc(np.pad(heights, 1, mode='edge'))
                ph.painter.drawPolyline([QPointF(x, y)
                                         for x, y in zip(xs.tolist(), ys.tolist())])
        ph.painter.restore()

    def _paint_legend(self, ph, gh, graph_idx):
        """List the channels in the top left of the graph, on top of the bars."""
        entries = []
        for ch in self.channel_groups[graph_idx]:
            prop = self.data_view.get_channel_prop(ch)
            entries.append((f"{ch} [{prop.units}]" if prop.units else ch,
                            channels.colors[prop.color]))

        metrics = QtGui.QFontMetrics(gh.channel_font)
        pad = 6 * ph.scale
        width = max(metrics.horizontalAdvance(label) for label, _ in entries)
        box = QRectF(gh.graph_area.left(), gh.graph_area.top(),
                     width + 2 * pad, metrics.height() * len(entries) + pad)

        ph.painter.save()
        ph.painter.setClipRect(gh.graph_area)
        ph.painter.setFont(gh.channel_font)
        ph.painter.fillRect(box, QtGui.QColor(32, 32, 32, 160))
        for idx, (label, color) in enumerate(entries):
            ph.painter.setPen(color)
            ph.painter.drawText(QPointF(box.left() + pad,
                                        box.top() + pad / 2 + metrics.ascent()
                                        + idx * metrics.height()),
                                label)
            # Drag the label to move the channel, or drop onto it to insert in front of it.
            row = QRectF(box.left(), box.top() + pad / 2 + idx * metrics.height(),
                         box.width(), metrics.height())
            self.channel_mouse_helpers.append(
                widgets.MouseHelperItem(
                    geometry=row.intersected(gh.graph_area),
                    clicks=[widgets.MouseHelperClick(Qt.MouseButton.LeftButton,
                                                     state_capture=self._select_channel,
                                                     move=self._drag_channel)],
                    channel=(graph_idx, self.channel_groups[graph_idx][idx]),
                    drop_target=(graph_idx, idx),
                    drop_rect=self._insert_indicator(ph, gh, row.top())))
        ph.painter.restore()
        return box

    def _insert_indicator(self, ph, gh, y):
        return QRectF(gh.graph_area.left(), y - 2 * ph.scale, gh.graph_area.width(), 4 * ph.scale)

    def _add_drop_zones(self, ph, gh, cell, legend_box, graph_idx):
        """Dropping near the sides of a graph makes a new graph there, otherwise joins this one."""
        area = gh.graph_area
        side = area.width() / 4
        left = QRectF(area.left(), area.top(), side, area.height())
        right = QRectF(area.right() - side, area.top(), side, area.height())
        join = self._insert_indicator(ph, gh, min(legend_box.bottom(), area.bottom()))
        for x1, x2, target, indicator in (
                (cell.left(), left.right(), (graph_idx, None), left),
                (left.right(), right.left(),
                 (graph_idx, len(self.channel_groups[graph_idx])), join),
                (right.left(), cell.right(), (graph_idx + 1, None), right)):
            self.graph_mouse_helpers.append(
                widgets.MouseHelperItem(geometry=QRectF(x1, 0, x2 - x1, ph.size.height()),
                                        drop_target=target, drop_rect=indicator))

    def _paint_note(self, ph, gh, data, graph_idx):
        """Show the sample count above a graph, and for the first graph also the data range."""
        # Count samples for the first channel, across all of its laps
        first_channel = self.channel_groups[graph_idx][0]
        samples = sum(len(values) for ch, _, values, _ in data if ch == first_channel)
        note = f"{samples:,} samples"
        if graph_idx == 0:
            note = f"{self.DATA_RANGES[self.data_range]}: {note}"
        ph.painter.setFont(gh.axis_font)
        ph.painter.setPen(gh.axis_pen)
        ph.painter.drawText(QRectF(gh.graph_area.left(), 0,
                                   gh.graph_area.width(), gh.graph_area.top()),
                            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, note)

    def _calc_bars(self, data):
        """Returns (bin edges, [(color, bar heights)]) for a graph, or None without distance data."""
        _, over_distance, percent = self.Y_UNITS[self.y_units]
        if over_distance and data and not any(np.any(weights) for _, _, _, weights in data):
            return None

        # Calculate histogram boundaries based on min/max of all the data.  Use 64-bit floats, since
        # 32-bit edges can collapse into zero width bins when the data barely varies.
        bin_edges = np.histogram_bin_edges([(float(np.min(values)), float(np.max(values)))
                                            for _, _, values, _ in data],
                                           bins=self.num_bins)

        # Calculate the bar heights, in seconds/meters or normalized so each dataset sums to 100%
        bars = []
        for _, color, values, weights in data:
            counts = np.histogram(values, bins=bin_edges, weights=weights)[0]
            if percent:
                counts = counts * (100. / (np.sum(counts) or 1))
            bars.append((color, counts))
        return bin_edges, bars

    def _calc_y_max(self, bars):
        """Returns the top of the Y axis, given the bars of all the graphs."""
        _, _, percent = self.Y_UNITS[self.y_units]
        # Cumulative bars reach the total, so they always need the full range.
        if self.auto_scale and not self.cumulative.isChecked():
            y_max = max((np.max(counts) for _, counts in bars), default=0)
        elif percent:
            y_max = 100
        else:
            y_max = max((np.sum(counts) for _, counts in bars), default=0)
        return y_max or (100 if percent else 1) # avoid an empty axis

    def _dec_pts(self, graph_idx):
        """Returns the number of decimals for the X axis: the most of any channel in the graph."""
        return max(self.data_view.get_channel_prop(ch).dec_pts
                   for ch in self.channel_groups[graph_idx])

    def _x_label_width(self, gh, histogram, graph_idx):
        """Returns the width of the widest X axis label of a graph, in pixels."""
        if histogram is None:
            return 0
        metrics = QtGui.QFontMetrics(gh.axis_font)
        return max(metrics.horizontalAdvance(f"{edge:.{self._dec_pts(graph_idx)}f}")
                   for edge in histogram[0])

    def _paint_graph(self, ph, gh, histograms, graph_idx): # histograms are from _calc_bars
        histogram = histograms[graph_idx]
        if histogram is None:
            ph.painter.setFont(gh.channel_font)
            ph.painter.setPen(QtGui.QColor(100, 100, 100))
            ph.painter.drawText(gh.graph_area, Qt.AlignmentFlag.AlignCenter, "No distance data")
            return
        bin_edges, bars = histogram

        # Custom built X axis using bins
        gh.x_axis = graphhelper.AxisGrid(bin_edges[0], bin_edges[-1], bin_edges[1] - bin_edges[0],
                                         gh.graph_area.width() / (bin_edges[-1] - bin_edges[0]),
                                         gh.graph_area.left(),
                                         bin_edges[0])

        # Draw dotted grid lines
        gh.paintXGrid()
        gh.paintYGrid()

        if self.use_lines:
            self._paint_lines(ph, gh, bars)
        else:
            self._paint_bars(ph, gh, bars)

        # X-axis labels, with the same precision as the channels
        label_width = self._x_label_width(gh, histogram, graph_idx)
        gh.x_axis.logical_tick_spacing *= math.ceil(
            max(60 * ph.scale, label_width + 10 * ph.scale)
            / (gh.x_axis.logical_tick_spacing * gh.x_axis.pixel_val_spacing))
        if graph_idx + 1 < len(histograms):
            # Skip a label at the right edge if it could run into the first label of the next graph,
            # which is centered on that graph's left edge, 10 pixels away.
            next_width = self._x_label_width(gh, histograms[graph_idx + 1], graph_idx + 1)
            margin = (label_width + next_width) / 2 - 5 * ph.scale
            gh.x_axis.logical_max_val -= gh.x_axis.invertRelative(max(0, margin))
        gh.paintXAxis(subtick=1, dec_pts=self._dec_pts(graph_idx))

    def paintEvent(self, e):
        ph = widgets.makePaintHelper(self, e)
        ph.painter.fillRect(ph.rect, QtGui.QColor(12, 12, 12))
        self.graph_mouse_helpers.clear()
        self.channel_mouse_helpers.clear()

        gh = graphhelper.GraphHelper(self, ph)
        if not self.data_view.ref_lap or not self.channel_groups:
            area = QRectF(QPointF(0, 0), ph.size)
            if not self.channel_groups:
                self.graph_mouse_helpers.append(
                    widgets.MouseHelperItem(geometry=area, drop_target=(0, None), drop_rect=area))
            ph.painter.setFont(gh.channel_font)
            ph.painter.setPen(QtGui.QColor(100, 100, 100))
            msg = ("No data loaded" if not self.data_view.ref_lap else
                   "Add channels to view histogram")
            ph.painter.drawText(area, Qt.AlignmentFlag.AlignCenter, msg)
        else:
            self._paint_graphs(ph)

        # Drag and drop indicator, if in progress
        if self.drop_indicator:
            ph.painter.fillRect(self.drop_indicator, QtGui.QColor(64, 64, 255, 192))
        self.lookupCursor()

    def _paint_graphs(self, ph):
        # Leave room at the top for the notes
        top = (QtGui.QFontMetrics(graphhelper.GraphHelper(self, ph).axis_font).height()
               + 4 * ph.scale)

        # Room to the left of each graph, in units of 50 pixels.  The first graph has the Y axis,
        # the others just have a small gap.
        label_sizes = [1] + [.2] * (len(self.channel_groups) - 1)
        graph_width = max(20 * ph.scale, # too narrow to be useful, but still has a valid axis
                          (ph.size.width() - sum(label_sizes) * 50 * ph.scale) / len(label_sizes))

        # All the graphs share the Y axis, so calculate everything before painting.
        datasets = [list(self._datasets(channel_list)) for channel_list in self.channel_groups]
        histograms = [self._calc_bars(data) for data in datasets]
        y_max = self._calc_y_max([bar for hist in histograms if hist for bar in hist[1]])

        left = 0
        for graph_idx, label_size in enumerate(label_sizes):
            cell = QRectF(left, top, label_size * 50 * ph.scale + graph_width,
                          ph.size.height() - top)
            left = cell.right()
            gh = graphhelper.GraphHelper(self, ph)
            gh.setArea(cell, label_size, 1)
            gh.setYAxis(0, y_max)

            self._paint_graph(ph, gh, histograms, graph_idx)
            if graph_idx == 0 and any(histograms):
                gh.paintYAxis()
            legend_box = self._paint_legend(ph, gh, graph_idx)
            gh.paintGraphFrame()
            self._paint_note(ph, gh, datasets[graph_idx], graph_idx)
            self._add_drop_zones(ph, gh, cell, legend_box, graph_idx)
            if graph_idx == 0:
                first_gh = gh

        first_gh.paintYLabel(self.Y_UNITS[self.y_units][0])
