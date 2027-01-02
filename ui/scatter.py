
# Copyright 2024, Scott Smith.  MIT License (see LICENSE).

"""XY Scatter plot: plot channels against each other."""

import bisect
import dataclasses
import math

import numpy as np

from PySide6 import QtGui
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QSlider

from . import channelgroups
from . import channels
from . import graphhelper
from . import graphsettings
from . import state
from . import widgets


class Scatter(channelgroups.ChannelGroupsWidget):
    """Component showing XY scatter plots, side by side with the same X channel and axes."""

    # Roughly how many samples to plot from each selected lap, or from each log's whole session if
    # that's the data range.  Anything with at least twice as many is thinned out.
    # Each panel has its own setting, within this range.
    MIN_SAMPLES = 1000
    MAX_SAMPLES = 10000 # also the default

    Y_AXIS_SIZE = .72 # one line of text (14 pixels) less, since the axis has no title

    FIT_LABEL = 'Show best linear fit'

    X_AXIS = -1 # used in place of a graph index, for dragging and dropping the X channel

    def __init__(self, data_view, state=None):
        super().__init__(data_view, state)
        self.num_samples = state.get('num_samples', self.MAX_SAMPLES) if state else self.MAX_SAMPLES
        self.show_fit = bool(state and state.get('show_fit', False))
        self.x_channel = state.get('x_channel') if state else None
        groups = state.get('channels', []) if state else []
        if groups and isinstance(groups[0], str):
            # Older workspaces have a single graph, stored as a list with the X channel first
            self.x_channel = groups[0]
            groups = [groups[1:]] if len(groups) > 1 else []
        self.channel_groups = [list(grp) for grp in groups] # Y channels
        self.setMinimumSize(200, 100)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
        self._add_properties_action(self.edit_properties)
        self._add_choice_menu('Data range', 'data_range', self.DATA_RANGES)
        self._add_check_action(self.LEGEND_LABEL, 'show_legend')
        self._add_check_action(self.FIT_LABEL, 'show_fit')
        self._settings_changed()
        data_view.values_change.connect(self.update)

    def save_state(self):
        return {
            'type': 'scatter',
            'base': self.parentWidget().save_state(),
            'x_channel': self.x_channel,
            'channels': self.channel_groups,
            'data_range': self.data_range,
            'num_samples': self.num_samples,
            'show_legend': self.show_legend,
            'show_fit': self.show_fit,
        }

    def channels(self):
        return super().channels() | ({self.x_channel} if self.x_channel else set())

    def addChannel(self, ch):
        if ch == self.x_channel:
            self.x_channel = None
        elif not self.x_channel and ch not in self.channels():
            self.x_channel = ch
        else:
            super().addChannel(ch)
            return
        self.data_view.data_change.emit()
        self.update()

    def _move_channel(self, source, ch, graph_idx, channel_idx):
        if graph_idx == self.X_AXIS:
            self._set_x_channel(source, ch)
        elif ch != self.x_channel:
            super()._move_channel(source, ch, graph_idx, channel_idx)
        elif source: # dragged away from the X axis
            self.x_channel = None
            super()._move_channel(None, ch, graph_idx, channel_idx)

    def _set_x_channel(self, source, ch):
        """Use ch for the X axis.  If it was a Y channel, then the old X channel takes its place."""
        if ch == self.x_channel:
            return
        groups = self.channel_groups
        if ch in super().channels():
            graph_idx = source[0] if source else next(idx for idx, grp in enumerate(groups)
                                                      if ch in grp)
            groups[graph_idx][groups[graph_idx].index(ch)] = self.x_channel
            groups = [[c for c in grp if c not in (None, ch)] for grp in groups]
            self.channel_groups = [grp for grp in groups if grp]
        self.x_channel = ch

    def updateCursor(self, old_cursor):
        self.update() # can we be more efficient?

    def edit_properties(self):
        # Apply changes as they are made, and put the old settings back on cancel.
        def apply():
            self.data_range = get_range()
            # Round to the nearest 100, for a tidier label
            self.num_samples = 100 * round(self.MIN_SAMPLES / 100
                                           * ratio ** (slider.value() / steps))
            self.show_legend = legend_check.isChecked()
            self.show_fit = fit_check.isChecked()
            samples_label.setText(f"{self.num_samples:,}")
            self._settings_changed()

        dia = graphsettings.PropertiesDialog('XY Scatter properties', apply)
        box = dia.add_box('Data')
        get_range = dia.add_radios(box, 'Range', self.DATA_RANGES, self.data_range, 1)

        # Logarithmic scale
        steps = 20
        ratio = self.MAX_SAMPLES / self.MIN_SAMPLES
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, steps)
        slider.setPageStep(steps // 4)
        slider.setMinimumWidth(150)
        slider.setValue(round(steps * math.log(self.num_samples / self.MIN_SAMPLES, ratio)))
        slider.valueChanged.connect(apply)
        samples_label = QLabel(f"{self.num_samples:,}")
        samples_label.setMinimumWidth(
            samples_label.fontMetrics().horizontalAdvance(f"{self.MAX_SAMPLES:,}"))
        row = QHBoxLayout()
        row.addWidget(slider)
        row.addWidget(samples_label)
        box.addRow('Dots (approximate)', row)

        appearance_box = dia.add_box('Appearance')
        legend_check = QCheckBox(self.LEGEND_LABEL)
        legend_check.setChecked(self.show_legend)
        legend_check.toggled.connect(apply)
        appearance_box.addRow(legend_check)
        fit_check = QCheckBox(self.FIT_LABEL)
        fit_check.setChecked(self.show_fit)
        fit_check.toggled.connect(apply)
        appearance_box.addRow(fit_check)
        dia.add_buttons()

        old_settings = (self.data_range, self.num_samples, self.show_legend, self.show_fit)
        if not dia.exec():
            (self.data_range, self.num_samples, self.show_legend,
             self.show_fit) = old_settings
            self._settings_changed()

    def _datasets(self, channel_list): # X channel, followed by the Y channels
        """Returns ([(Y channel colors, points, fits) for each lap], # samples).

        points has (X values, Y values) for each Y channel, or None if there aren't any.
        fits has the best fit line for each Y channel (see _fit_line), if enabled."""
        data = []
        total = 0
        # Traverse laps in reverse order so main lap is on top
        for lap, color, idx in self._range_laps()[::-1]:
            cds = [self.data_view.get_channel_data(lap, ch) for ch in channel_list]
            start_time, end_time = self._time_range(lap)
            start_idx = bisect.bisect_left(cds[0].timecodes, start_time)
            end_idx = bisect.bisect_right(cds[0].timecodes, end_time)
            if start_idx >= end_idx:
                continue

            vals_x = np.asarray(cds[0].values[start_idx:end_idx])
            total += np.count_nonzero(np.isfinite(vals_x))
            step = max(1, len(vals_x) // self.num_samples)
            vals_x = vals_x[::step]
            timecodes = np.asarray(cds[0].timecodes[start_idx:end_idx])[::step]

            points = []
            for cd in cds[1:]:
                points.append(None)
                if len(cd.values) == 0:
                    continue
                # Align on timecodes: interpolate Y onto X timecodes
                vals_y = np.interp(timecodes, cd.timecodes, cd.values)
                selector = np.isfinite(vals_x) & np.isfinite(vals_y)
                if np.any(selector):
                    points[-1] = (vals_x[selector], vals_y[selector])
            data.append(([color if idx != 1 else channels.colors[cd.color] for cd in cds[1:]],
                         points,
                         [self._fit_line(cds[0], cd, start_idx, end_idx) for cd in cds[1:]]
                         if self.show_fit else []))
        return data, total

    @staticmethod
    def _fit_line(x_data, y_data, start_idx, end_idx):
        """Returns the end points of the least squares fit of Y to all the X samples in the range.

        They are ((x1, y1), (x2, y2)), or None if there's no such line."""
        if len(y_data.values) == 0:
            return None
        vals_x = np.asarray(x_data.values[start_idx:end_idx], dtype=np.float64)
        vals_y = np.interp(x_data.timecodes[start_idx:end_idx],
                           y_data.timecodes, y_data.values)
        selector = np.isfinite(vals_x) & np.isfinite(vals_y)
        vals_x = vals_x[selector]
        vals_y = vals_y[selector]
        if len(vals_x) == 0 or np.min(vals_x) == np.max(vals_x):
            return None
        mean_x = np.mean(vals_x)
        mean_y = np.mean(vals_y)
        delta_x = vals_x - mean_x
        slope = np.dot(delta_x, vals_y - mean_y) / np.dot(delta_x, delta_x)
        return tuple((float(x), float(mean_y + slope * (x - mean_x)))
                     for x in (np.min(vals_x), np.max(vals_x)))

    def _cursor_values(self, lap, channel_list):
        """Returns the value of each channel at the cursor, or None where there isn't any."""
        time = self.data_view.cursor2outTime(lap)
        vals = [self.data_view.get_channel_data(lap, ch).interp(time) for ch in channel_list]
        return [val if val is not None and math.isfinite(val) else None for val in vals]

    def _paint_message(self, ph, gh, rect, msg):
        ph.painter.setFont(gh.channel_font)
        ph.painter.setPen(QtGui.QColor(100, 100, 100))
        ph.painter.drawText(rect, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, msg)

    def _paint_note(self, ph, gh, data, total, graph_idx):
        """Show the sample count above a graph, and for the first graph also the data range."""
        # Count samples for the first Y channel, across all of its laps
        shown = sum(len(points[0][0]) for _, points, _ in data if points[0])
        note = f"{total:,} samples" if shown == total else f"{shown:,} of {total:,} samples"
        if graph_idx == 0:
            note = f"{self.DATA_RANGES[self.data_range]}: {note}"
        ph.painter.setFont(gh.axis_font)
        ph.painter.setPen(gh.axis_pen)
        ph.painter.drawText(QRectF(gh.graph_area.left(), 0,
                                   gh.graph_area.width(), gh.graph_area.top()),
                            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, note)

    def _paint_dots(self, ph, gh, data):
        ph.painter.save()
        ph.painter.setClipRect(gh.graph_area)
        dot_size = max(1.5, 2 * ph.scale)
        for colors, lap_points, _ in data:
            for color, points in zip(colors[::-1], lap_points[::-1]):
                if points is None: continue
                pen = QtGui.QPen(color)
                pen.setWidth(1)
                brush = QtGui.QBrush(
                    QtGui.QColor(color.red(), color.green(), color.blue(), 128))
                graphhelper.paintDots(ph.painter, gh.x_axis.calc(points[0]),
                                      gh.y_axis.calc(points[1]), dot_size, pen, brush)
        ph.painter.restore()

    def _paint_fits(self, ph, gh, data):
        ph.painter.save()
        ph.painter.setClipRect(gh.graph_area)
        ph.painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        for colors, _, fits in data:
            for color, fit in list(zip(colors, fits))[::-1]: # first channel on top
                if fit is None: continue
                ends = [QPointF(gh.x_axis.calc(x), gh.y_axis.calc(y)) for x, y in fit]
                # Outline the line, since the dots behind it have the same color
                for pen_color, width in ((Qt.GlobalColor.black, 4), (color, 1.5)):
                    pen = QtGui.QPen(pen_color)
                    pen.setWidthF(width * ph.scale)
                    ph.painter.setPen(pen)
                    ph.painter.drawLine(*ends)
        ph.painter.restore()

    def _paint_cursors(self, ph, gh, channel_list):
        """Mark the cursor position of every lap, even if laps share their dots."""
        ph.painter.save()
        ph.painter.setClipRect(gh.graph_area)
        cursor_width = 6 * ph.scale
        for lap, lap_color, idx in self.data_view.get_laps()[::-1]:
            vals = self._cursor_values(lap, channel_list)
            if vals[0] is None:
                continue # Need X axis
            val_x = gh.x_axis.calc(vals[0])
            for ch, val_y in list(zip(channel_list, vals))[:0:-1]: # Y channels, first one on top
                if val_y is None: continue
                val_y = gh.y_axis.calc(val_y)
                color = (lap_color if idx != 1 else
                         channels.colors[self.data_view.get_channel_prop(ch).color])

                pens = [QtGui.QPen(Qt.black), QtGui.QPen(color)]
                pens[0].setWidth(5)
                pens[1].setWidth(3)
                for pen in pens:
                    pen.setCapStyle(Qt.RoundCap)
                    ph.painter.setPen(pen)
                    ph.painter.drawLine(val_x - cursor_width, val_y, val_x + cursor_width, val_y)
                    ph.painter.drawLine(val_x, val_y - cursor_width, val_x, val_y + cursor_width)
        ph.painter.restore()

    def _legend_laps(self):
        """Returns the laps to show cursor values for."""
        return [lap for lap in (self.data_view.ref_lap, self.data_view.alt_lap) if lap]

    def _channel_label(self, ch):
        units = self.data_view.get_channel_prop(ch).units
        return f"{ch} [{units}]" if units else ch

    def _paint_legend(self, ph, gh, graph_idx, has_axes):
        """List the Y channels and their cursor values in the top left of the graph."""
        dv = self.data_view
        channel_list = self.channel_groups[graph_idx]
        metrics = QtGui.QFontMetrics(gh.channel_font)
        space = metrics.horizontalAdvance('\u25bc ')
        name_width = 2 * space + max(metrics.horizontalAdvance(self._channel_label(ch))
                                     for ch in channel_list)
        laps = self._legend_laps() if has_axes else []
        value_width = 0
        if laps:
            dec_pts = max(dv.get_channel_prop(ch).dec_pts for ch in channel_list)
            value_width = space + max(
                metrics.horizontalAdvance(f"{val:.{dec_pts}f}")
                for val in (gh.y_axis.logical_min_val, gh.y_axis.logical_max_val))

        pad = 6 * ph.scale
        box = QRectF(gh.graph_area.left(), gh.graph_area.top(),
                     pad + name_width + value_width * len(laps),
                     2 * pad + metrics.height() * len(channel_list))
        lap_vals = [self._cursor_values(lap, channel_list) for lap in laps]

        ph.painter.save()
        ph.painter.setClipRect(gh.graph_area)
        ph.painter.setFont(gh.channel_font)
        ph.painter.fillRect(box, QtGui.QColor(32, 32, 32, 160))
        for idx, ch in enumerate(channel_list):
            prop = dv.get_channel_prop(ch)
            row = QRectF(box.left(), box.top() + idx * metrics.height(),
                         box.width(), metrics.height())
            x = row.left() + pad
            y = row.top() + metrics.ascent()
            ph.painter.setPen(channels.colors[prop.color])
            ph.painter.drawText(QPointF(x, y), self._channel_label(ch))
            x += name_width
            for lap, vals in zip(laps, lap_vals):
                if lap is not dv.ref_lap:
                    ph.painter.setPen(state.lap_colors[1])
                if vals[idx] is not None:
                    ph.painter.drawText(QPointF(x, y), f"{vals[idx]:.{prop.dec_pts}f}")
                x += value_width
            self._add_channel_handle(ph, gh, row, graph_idx, idx)
        ph.painter.restore()
        return box

    def _paint_x_label(self, ph, gh, has_axes):
        """Show the X channel and its cursor values below the axis.  Drag it to move the channel."""
        metrics = QtGui.QFontMetrics(gh.axis_font)
        gap = 10 * ph.scale
        row = QRectF(gh.graph_area.left(), gh.graph_area.bottom() + 16 * ph.scale,
                     gh.graph_area.width(), 16 * ph.scale)

        values = []
        value_width = 0
        if has_axes:
            dec_pts = self.data_view.get_channel_prop(self.x_channel).dec_pts
            laps = self._legend_laps()
            prefixes = ['\u278a ', '\u278b '] if len(laps) > 1 else ['']
            for prefix, lap in zip(prefixes, laps):
                val = self._cursor_values(lap, [self.x_channel])[0]
                values.append('' if val is None else f"{prefix}{val:.{dec_pts}f}")
            # Reserve enough room for any value, so that the label doesn't move with the cursor
            value_width = gap + max(
                metrics.horizontalAdvance(f"{prefixes[0]}{val:.{dec_pts}f}")
                for val in (gh.x_axis.logical_min_val, gh.x_axis.logical_max_val))

        # Shorten the name if the graph is too narrow for everything
        name = metrics.elidedText(self._channel_label(self.x_channel),
                                  Qt.TextElideMode.ElideRight,
                                  int(max(3 * gap, row.width() - value_width * len(values))))
        name_width = metrics.horizontalAdvance(name)
        x = row.left() + max(0, (row.width() - name_width - value_width * len(values)) / 2)
        y = row.top() + metrics.ascent()

        ph.painter.save()
        ph.painter.setClipRect(row)
        ph.painter.setFont(gh.axis_font)
        ph.painter.setPen(gh.axis_pen)
        ph.painter.drawText(QPointF(x, y), name)
        for idx, value in enumerate(values):
            ph.painter.drawText(QPointF(x + name_width + gap + idx * value_width, y), value)
        ph.painter.restore()

        self.channel_mouse_helpers.append(
            widgets.MouseHelperItem(geometry=QRectF(x, row.top(), name_width, row.height()),
                                    clicks=[self._drag_click()],
                                    channel=(self.X_AXIS, self.x_channel)))

    def _paint_x_axis(self, ph, gh, graph_idx):
        axis = gh.x_axis
        ticks = axis.tickVals()
        if graph_idx + 1 < len(self.channel_groups) and len(ticks):
            # Skip the last label if it would run into the first label of the next graph, which has
            # the same axis, 10 pixels to the right of this graph.
            decimals = max(0, -math.floor(math.log10(axis.logical_tick_spacing) + .01))
            metrics = QtGui.QFontMetrics(gh.axis_font)
            needed = (metrics.horizontalAdvance(f"{ticks[0]:.{decimals}f}")
                      + metrics.horizontalAdvance(f"{ticks[-1]:.{decimals}f}")) / 2 + 6 * ph.scale
            if (gh.graph_area.width() + 10 * ph.scale
                - (ticks[-1] - ticks[0]) * axis.pixel_val_spacing < needed):
                axis = dataclasses.replace(
                    axis, logical_max_val=ticks[-1] - axis.logical_tick_spacing / 2)
        gh.paintXAxis(axis)

    def paintEvent(self, e):
        ph = widgets.makePaintHelper(self, e)
        ph.painter.fillRect(ph.rect, QtGui.QColor(12, 12, 12))
        self.graph_mouse_helpers.clear()
        self.channel_mouse_helpers.clear()

        area = QRectF(QPointF(0, 0), ph.size)
        gh = graphhelper.GraphHelper(self, ph)
        if not self.data_view.ref_lap:
            self._paint_message(ph, gh, area, "No data loaded")
        elif self.channel_groups:
            self._paint_graphs(ph)
        elif self.x_channel:
            self._paint_message(ph, gh, area, "Add 1 more channel: X axis = "
                                f"'{self.x_channel}', next channel = Y axis")
            self.graph_mouse_helpers.append(
                widgets.MouseHelperItem(geometry=area, drop_target=(0, None), drop_rect=area))
        else:
            self._paint_message(ph, gh, area, "Add 2 channels: first = X axis, second = Y axis")
            self.graph_mouse_helpers.append(
                widgets.MouseHelperItem(geometry=area, drop_target=(self.X_AXIS, None),
                                        drop_rect=area))

        # Drag and drop indicator, if in progress
        if self.drop_indicator:
            ph.painter.fillRect(self.drop_indicator, QtGui.QColor(64, 64, 255, 192))
        self.lookupCursor()

    def _paint_graphs(self, ph):
        # All the graphs have the same axes, so gather everything before painting.
        datasets = [self._datasets([self.x_channel] + grp) if self.x_channel else ([], 0)
                    for grp in self.channel_groups]
        all_points = [points for data, _ in datasets for _, lap_points, _ in data
                      for points in lap_points if points]
        if all_points:
            x_range = (min(np.min(vals_x) for vals_x, _ in all_points),
                       max(np.max(vals_x) for vals_x, _ in all_points))
            y_range = (min(np.min(vals_y) for _, vals_y in all_points),
                       max(np.max(vals_y) for _, vals_y in all_points))

        for graph_idx, (cell, label_size) in enumerate(self._graph_cells(ph, 25 * ph.scale)):
            gh = graphhelper.GraphHelper(self, ph)
            gh.setArea(cell, label_size, 2)
            if all_points:
                gh.setXAxis(*x_range)
                gh.setYAxis(*y_range)
                gh.paintXGrid()
                gh.paintYGrid()
                self._paint_dots(ph, gh, datasets[graph_idx][0])
                self._paint_fits(ph, gh, datasets[graph_idx][0])
                self._paint_cursors(ph, gh, [self.x_channel] + self.channel_groups[graph_idx])
            else:
                self._paint_message(ph, gh, gh.graph_area, "No data in this range"
                                    if self.x_channel else "Add a channel for the X axis")
            legend_box = (self._paint_legend(ph, gh, graph_idx, bool(all_points))
                          if self.show_legend else None)
            gh.paintGraphFrame()
            if all_points:
                self._paint_x_axis(ph, gh, graph_idx)
                if graph_idx == 0:
                    gh.paintYAxis()
                self._paint_note(ph, gh, *datasets[graph_idx], graph_idx)
            if self.x_channel:
                self._paint_x_label(ph, gh, bool(all_points))
            self._add_drop_zones(ph, gh, cell, legend_box, graph_idx)

        # Dropping anywhere below the graphs replaces the X channel
        strip = QRectF(0, gh.graph_area.bottom(), ph.size.width(),
                       ph.size.height() - gh.graph_area.bottom())
        self.channel_mouse_helpers.append(
            widgets.MouseHelperItem(geometry=strip, drop_target=(self.X_AXIS, None),
                                    drop_rect=strip))
