
# Copyright 2027, Scott Smith.  MIT License (see LICENSE).

"""Side by side graphs of channels, rearranged by drag and drop (histogram, scatter)."""

from PySide6 import QtGui
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import QApplication

from . import channels
from . import graphsettings
from . import widgets


class ChannelGroupsWidget(graphsettings.GraphSettingsWidget):
    """Base class for components with side by side graphs, which share the Y axis."""

    LEGEND_LABEL = 'Show legend'
    Y_AXIS_SIZE = 1 # width of the area left of the first graph, in units of 50 pixels

    def __init__(self, data_view, state=None):
        super().__init__(data_view, state)
        self.channel_groups = [] # channels in each graph, from left to right
        # The legend is the list of channels on top of each graph
        self.show_legend = bool(state.get('show_legend', True)) if state else True
        self.graph_mouse_helpers = []
        self.addMouseHelperTop(self.graph_mouse_helpers)
        self.channel_mouse_helpers = [] # takes priority over graph_mouse_helpers
        self.addMouseHelperTop(self.channel_mouse_helpers)
        self.setAcceptDrops(True) # for adding and rearranging channels
        self.drag_source = None # (graph index, channel) last clicked on
        self.drop_indicator = None # QRectF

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

    def _graph_cells(self, ph, top):
        """Returns [(QRectF, size of the area left of the graph, in units of 50 pixels)]."""
        # The first graph has the Y axis, the others just have a small gap.
        label_sizes = [self.Y_AXIS_SIZE] + [.2] * (len(self.channel_groups) - 1)
        graph_width = max(20 * ph.scale, # too narrow to be useful, but still has a valid axis
                          (ph.size.width() - sum(label_sizes) * 50 * ph.scale) / len(label_sizes))
        cells = []
        left = 0
        for label_size in label_sizes:
            cell = QRectF(left, top, label_size * 50 * ph.scale + graph_width,
                          ph.size.height() - top)
            left = cell.right()
            cells.append((cell, label_size))
        return cells

    def _add_channel_handle(self, ph, gh, row, graph_idx, channel_idx):
        """Drag a legend row to move the channel, or drop onto it to insert in front of it."""
        self.channel_mouse_helpers.append(
            widgets.MouseHelperItem(
                geometry=row.intersected(gh.graph_area),
                clicks=[self._drag_click()],
                channel=(graph_idx, self.channel_groups[graph_idx][channel_idx]),
                drop_target=(graph_idx, channel_idx),
                drop_rect=self._insert_indicator(ph, gh, row.top())))

    def _drag_click(self):
        return widgets.MouseHelperClick(Qt.MouseButton.LeftButton,
                                        state_capture=self._select_channel,
                                        move=self._drag_channel)

    def _insert_indicator(self, ph, gh, y):
        return QRectF(gh.graph_area.left(), y - 2 * ph.scale, gh.graph_area.width(), 4 * ph.scale)

    def _add_drop_zones(self, ph, gh, cell, legend_box, graph_idx): # legend_box is None if hidden
        """Dropping near the sides of a graph makes a new graph there, otherwise joins this one."""
        area = gh.graph_area
        side = area.width() / 4
        left = QRectF(area.left(), area.top(), side, area.height())
        right = QRectF(area.right() - side, area.top(), side, area.height())
        join = self._insert_indicator(ph, gh, min(legend_box.bottom(), area.bottom())
                                      if legend_box else area.top())
        for x1, x2, target, indicator in (
                (cell.left(), left.right(), (graph_idx, None), left),
                (left.right(), right.left(),
                 (graph_idx, len(self.channel_groups[graph_idx])), join),
                (right.left(), cell.right(), (graph_idx + 1, None), right)):
            self.graph_mouse_helpers.append(
                widgets.MouseHelperItem(geometry=QRectF(x1, 0, x2 - x1, ph.size.height()),
                                        drop_target=target, drop_rect=indicator))
