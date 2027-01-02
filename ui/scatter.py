
# Copyright 2024, Scott Smith.  MIT License (see LICENSE).

"""XY Scatter plot: plot two channels against each other."""

import bisect
import math

import numpy as np

from PySide6 import QtGui
from PySide6.QtCore import QPointF, QRectF, QSizeF, Qt

from . import channels
from . import graphhelper
from . import graphsettings
from . import state
from . import widgets


class Scatter(graphsettings.GraphSettingsWidget):
    """Component showing XY scatter plot of two channels."""

    # Roughly how many samples to plot from each selected lap, or from each log's whole session if
    # that's the data range.  Anything with at least twice as many is thinned out.
    MAX_SAMPLES = 10000

    def __init__(self, data_view, state=None):
        super().__init__(data_view, state)
        self.channel_list = list(state['channels']) if state and 'channels' in state else []
        self.setMinimumSize(200, 100)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
        self._add_properties_action(self.edit_properties)
        self._add_choice_menu('Data range', 'data_range', self.DATA_RANGES)
        self._settings_changed()
        data_view.values_change.connect(self.update)

    def save_state(self):
        return {
            'type': 'scatter',
            'base': self.parentWidget().save_state(),
            'channels': self.channel_list,
            'data_range': self.data_range,
        }

    def channels(self):
        return set(self.channel_list)

    def addChannel(self, ch):
        if ch in self.channel_list:
            self.channel_list.remove(ch)
        else:
            self.channel_list.append(ch)
        self.data_view.data_change.emit()
        self.update()

    def updateCursor(self, old_cursor):
        self.update() # can we be more efficient?

    def edit_properties(self):
        # Apply changes as they are made, and put the old settings back on cancel.
        def apply():
            self._change_setting('data_range', get_range())

        dia = graphsettings.PropertiesDialog('XY Scatter properties', apply)
        get_range = dia.add_radios(dia.add_box('Data'), 'Range', self.DATA_RANGES,
                                   self.data_range, 1)
        dia.add_buttons()

        old_range = self.data_range
        if not dia.exec():
            self._change_setting('data_range', old_range)

    def _datasets(self):
        """Returns ([(Y channel colors, [(X values, Y values) or None per Y channel])], # samples).

        Without any valid points, a Y channel has None instead of the values."""
        data = []
        total = 0
        # Traverse laps in reverse order so main lap is on top
        for lap, color, idx in self._range_laps()[::-1]:
            cds = [self.data_view.get_channel_data(lap, ch) for ch in self.channel_list]
            start_time, end_time = self._time_range(lap)
            start_idx = bisect.bisect_left(cds[0].timecodes, start_time)
            end_idx = bisect.bisect_right(cds[0].timecodes, end_time)
            if start_idx >= end_idx:
                continue

            vals_x = np.asarray(cds[0].values[start_idx:end_idx])
            total += np.count_nonzero(np.isfinite(vals_x))
            step = max(1, len(vals_x) // self.MAX_SAMPLES)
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
                         points))
        return data, total

    def _cursor_values(self, lap):
        """Returns the value of each channel at the cursor, or None where there isn't any."""
        time = self.data_view.cursor2outTime(lap)
        vals = [self.data_view.get_channel_data(lap, ch).interp(time) for ch in self.channel_list]
        return [val if val is not None and math.isfinite(val) else None for val in vals]

    def _paint_note(self, ph, gh, data, total):
        """Show the data range and sample count above the graph."""
        # Count samples for the first Y channel, across all of its laps
        shown = sum(len(points[0][0]) for _, points in data if points[0])
        count = f"{total:,}" if shown == total else f"{shown:,} of {total:,}"
        ph.painter.setFont(gh.axis_font)
        ph.painter.setPen(gh.axis_pen)
        ph.painter.drawText(QRectF(gh.graph_area.left(), 0,
                                   gh.graph_area.width(), gh.graph_area.top()),
                            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                            f"{self.DATA_RANGES[self.data_range]}: {count} samples")

    def paintEvent(self, e):
        ph = widgets.makePaintHelper(self, e)
        ph.painter.fillRect(ph.rect, QtGui.QColor(12, 12, 12))

        gh = graphhelper.GraphHelper(self, ph)
        gh.setArea(QRectF(QPointF(0, 0), ph.size).adjusted(0, 25 * ph.scale, 0, 0), 1, 2)

        ph.painter.setFont(gh.channel_font)

        dv = self.data_view
        if not dv.ref_lap:
            ph.painter.setPen(QtGui.QColor(100, 100, 100))
            ph.painter.drawText(ph.rect, Qt.AlignmentFlag.AlignCenter, "No data loaded")
            return

        if len(self.channel_list) == 0:
            ph.painter.setPen(QtGui.QColor(100, 100, 100))
            msg = "Add 2 channels: first = X axis, second = Y axis"
            ph.painter.drawText(ph.rect, Qt.AlignmentFlag.AlignCenter, msg)
            return

        if len(self.channel_list) == 1:
            ph.painter.setPen(QtGui.QColor(100, 100, 100))
            msg = "Add 1 more channel: X axis = '%s', next channel = Y axis" % self.channel_list[0]
            ph.painter.drawText(ph.rect, Qt.AlignmentFlag.AlignCenter, msg)
            return

        data, total = self._datasets()
        all_points = [points for _, lap_points in data for points in lap_points if points]
        if not all_points:
            ph.painter.setPen(QtGui.QColor(100, 100, 100))
            ph.painter.drawText(ph.rect, Qt.AlignmentFlag.AlignCenter, "No data in this range")
            return

        # The cursors always include every lap, even if laps share their dots.
        cursors = []
        ref_vals = None
        alt_vals = None
        for lap, color, idx in dv.get_laps()[::-1]:
            # cds will represent the reference lap, since it's last
            cds = [dv.get_channel_data(lap, ch) for ch in self.channel_list]
            vals = self._cursor_values(lap)
            if vals[0] is None:
                continue # Need X axis
            cursors.append(([color if idx != 1 else channels.colors[cd.color] for cd in cds[1:]],
                            vals))
            if idx == 1: ref_vals = vals
            if idx == 2: alt_vals = vals

        gh.setXAxis(min(np.min(vals_x) for vals_x, _ in all_points),
                    max(np.max(vals_x) for vals_x, _ in all_points))
        gh.setYAxis(min(np.min(vals_y) for _, vals_y in all_points),
                    max(np.max(vals_y) for _, vals_y in all_points))

        gh.paintXGrid()
        gh.paintYGrid()

        ph.painter.save()
        ph.painter.setClipRect(gh.graph_area)
        ph.painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        dot_size = max(1.5, 2 * ph.scale)
        for colors, lap_points in data:
            for color, points in zip(colors[::-1], lap_points[::-1]):
                if points is None: continue
                pen = QtGui.QPen(color)
                pen.setWidth(1)
                ph.painter.setPen(pen)
                ph.painter.setBrush(QtGui.QBrush(
                    QtGui.QColor(color.red(), color.green(), color.blue(), 128)))

                for x, y in zip(gh.x_axis.calc(points[0]).tolist(),
                                gh.y_axis.calc(points[1]).tolist()):
                    ph.painter.drawEllipse(QPointF(x, y), dot_size, dot_size)
        ph.painter.restore()

        # paint cursors
        ph.painter.save()
        ph.painter.setClipRect(gh.graph_area)
        cursor_width = 6 * ph.scale
        for colors, vals in cursors:
            val_x = gh.x_axis.calc(vals[0])
            for color, val_y in zip(colors[::-1], vals[1:][::-1]):
                if val_y is None: continue
                val_y = gh.y_axis.calc(val_y)

                pens = [QtGui.QPen(Qt.black), QtGui.QPen(color)]
                pens[0].setWidth(5)
                pens[1].setWidth(3)
                for pen in pens:
                    pen.setCapStyle(Qt.RoundCap)
                    ph.painter.setPen(pen)
                    ph.painter.drawLine(val_x - cursor_width, val_y, val_x + cursor_width, val_y)
                    ph.painter.drawLine(val_x, val_y - cursor_width, val_x, val_y + cursor_width)
        ph.painter.restore()

        # Axis labels
        ph.painter.setPen(gh.axis_pen)
        ph.painter.setFont(gh.axis_font)
        x_units = cds[0].units if cds[0].units else ''

        # X axis label
        ch_x = self.channel_list[0]
        x_label = f"{ch_x} [{x_units}]" if x_units else ch_x
        axis_space = 16 * ph.scale
        val_space = 40 * ph.scale
        nref = 2 if alt_vals else 1
        if alt_vals:
            val_space += 8 * ph.scale
        rect = ph.painter.drawText(
            int(gh.graph_area.left()), int(gh.graph_area.bottom() + axis_space),
            int(gh.graph_area.width() - val_space * 0.5  * nref),
            int(axis_space),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
            x_label)
        if ref_vals:
            ph.painter.drawText(rect.right() + 10 * ph.scale,
                                int(gh.graph_area.bottom() + axis_space),
                                int(gh.graph_area.width()), int(axis_space),
                                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
                                '%s%.*f' % ('\u278a ' if alt_vals else '',
                                            cds[0].dec_pts, ref_vals[0]))
        if alt_vals:
            ph.painter.drawText(rect.right() + 10 * ph.scale + val_space,
                                int(gh.graph_area.bottom() + axis_space),
                                int(gh.graph_area.width()), int(axis_space),
                                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
                                '\u278b %.*f' % (cds[0].dec_pts, alt_vals[0]))


        # Y axis legend
        names_with_units = [f'{ch} [{cd.units}]' if cd.units else ch
                            for ch, cd in zip(self.channel_list[1:], cds[1:])]
        # font for data stats
        font = gh.channel_font
        ph.painter.setFont(font)
        fontMetrics = QtGui.QFontMetrics(font)
        M_space = fontMetrics.horizontalAdvance('\u25bc ')
        self.channel_name_width = max(fontMetrics.horizontalAdvance(name) for name in names_with_units) + 2 * M_space
        self.channel_ind_width = M_space if self.channel_name_width else 0
        self.channel_value_width = M_space + max(
            fontMetrics.horizontalAdvance('%.*f' % (cds[1].dec_pts, gh.y_axis.logical_min_val)),
            fontMetrics.horizontalAdvance('%.*f' % (cds[1].dec_pts, gh.y_axis.logical_max_val)))
        self.channel_opt_width = 2 * (self.channel_value_width
                                      if self.channel_name_width and self.data_view.alt_lap
                                      else 0)
        # color background for text
        ph.painter.fillRect(QRectF(gh.graph_area.topLeft(),
                                   QSizeF(self.channel_ind_width + self.channel_name_width +
                                          self.channel_value_width + self.channel_opt_width,
                                          12 + fontMetrics.height() * len(names_with_units))),
                            QtGui.QColor(32, 32, 32, 160))

        pen2 = QtGui.QPen(state.lap_colors[1])
        pen2.setStyle(Qt.SolidLine)
        next_y = gh.graph_area.top()
        start_x = gh.graph_area.left() + 6
        for idx, (name, cd) in enumerate(zip(names_with_units, cds[1:])):
            # set pen for data
            y = next_y
            next_y += fontMetrics.height()

            pen = QtGui.QPen(channels.colors[cd.color])
            ph.painter.setPen(pen)

            if idx == len(names_with_units) - 1:
                ph.painter.drawText(start_x, y,
                                    self.channel_ind_width, fontMetrics.height(),
                                    Qt.AlignTop | Qt.AlignLeft | Qt.TextSingleLine,
                                    '\u25aa')
            ph.painter.drawText(start_x + self.channel_ind_width, y,
                                self.channel_name_width, fontMetrics.height(),
                                Qt.AlignTop | Qt.AlignLeft | Qt.TextSingleLine,
                                name)
            if ref_vals and ref_vals[idx+1] is not None:
                ph.painter.drawText(start_x + self.channel_ind_width + self.channel_name_width, y,
                                    self.channel_value_width, fontMetrics.height(),
                                    Qt.AlignTop | Qt.AlignLeft | Qt.TextSingleLine,
                                    '%.*f' % (cd.dec_pts, ref_vals[idx+1]))

            if alt_vals and alt_vals[idx+1] is not None:
                ph.painter.setPen(pen2)
                ph.painter.drawText(start_x + self.channel_ind_width
                                    + self.channel_name_width + self.channel_value_width,
                                    y, self.channel_value_width, fontMetrics.height(),
                                    Qt.AlignTop | Qt.AlignLeft | Qt.TextSingleLine,
                                    '%.*f' % (cd.dec_pts, alt_vals[idx+1]))

        # Graph frame and axis
        gh.paintGraphFrame()
        gh.paintXAxis()
        gh.paintYAxis()
        self._paint_note(ph, gh, data, total)
