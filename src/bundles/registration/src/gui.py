# vim: set expandtab shiftwidth=4 softtabstop=4:

# === UCSF ChimeraX Copyright ===
# Copyright 2016 Regents of the University of California.
# All rights reserved.  This software provided pursuant to a
# license agreement containing restrictions on its disclosure,
# duplication and use.  For details see:
# https://www.rbvi.ucsf.edu/chimerax/docs/licensing.html
# This notice must be embedded in or attached to all copies,
# including partial copies, of the software or any revisions
# or derivations thereof.
# === UCSF ChimeraX Copyright ===

from Qt.QtWidgets import (
    QCheckBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QScrollArea, QVBoxLayout, QWidget,
)

from chimerax.core.tools import ToolInstance
from chimerax.ui import MainToolWindow


class RegistrationUI(ToolInstance):
    name = "Registration"
    SESSION_ENDURING = False
    SESSION_SAVE = False

    def __init__(self, session, ti):
        super().__init__(session, ti.name)
        self.display_name = "ChimeraX Registration"
        self.tool_window = MainToolWindow(self)
        parent = self.tool_window.ui_area
        layout = QVBoxLayout(parent)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        layout.addWidget(scroll)
        content = QWidget()
        scroll.setWidget(content)
        body = QVBoxLayout(content)
        intro = QLabel(
            "Please take a few moments to describe your use of ChimeraX. "
            "The information you provide helps us to document the impact of ChimeraX "
            "on the scientific community and is used in aggregate to secure continued "
            "funding. No individual data will be released."
        )
        intro.setWordWrap(True)
        body.addWidget(intro)

        from .nag import check_registration
        from .cmd import FundingSources, ResearchAreas
        expiration = check_registration()
        if expiration is None:
            status = "Your copy of ChimeraX is unregistered."
        else:
            status = f"Your copy of ChimeraX is already registered through {expiration:%x}."
        body.addWidget(QLabel(status))

        form = QFormLayout()
        body.addLayout(form)
        self._name = QLineEdit()
        self._email = QLineEdit()
        self._organization = QLineEdit()
        self._comment = QLineEdit()
        form.addRow("Name (required)", self._name)
        form.addRow("E-mail (required)", self._email)
        form.addRow("Organization", self._organization)
        self._research, self._research_other = self._add_options(
            form, "Research areas", ResearchAreas, "Other research area", capitalize=True)
        self._funding, self._funding_other = self._add_options(
            form, "Funding sources", FundingSources, "Other funding source")
        form.addRow("Comments", self._comment)

        self._discussion = self._mailing_list(body, "users", "ChimeraX users mailing list")
        self._announcements = self._mailing_list(
            body, "announce", "ChimeraX announcements mailing list", " (~2–3 messages per year)")
        self._announcements.setChecked(True)
        body.addStretch()
        submit = QPushButton("Register")
        submit.clicked.connect(self._register)
        layout.addWidget(submit)
        parent.resize(575, 575)
        self.tool_window.manage(placement=None)

    @staticmethod
    def _add_options(form, title, options, other_label, *, capitalize=False):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        boxes = {}
        for option in options:
            text = option[:1].upper() + option[1:] if capitalize or option == "other" else option
            box = boxes[option] = QCheckBox(text)
            layout.addWidget(box)
        other = QLineEdit()
        other.setAccessibleName(other_label)
        other.setPlaceholderText(other_label)
        layout.addWidget(other)
        form.addRow(title, panel)
        return boxes, other

    @staticmethod
    def _mailing_list(layout, name, title, suffix=""):
        row = QHBoxLayout()
        box = QCheckBox("Add me to the")
        box.setAccessibleName(f"Add me to the {title}")
        link = QLabel(
            f'<a href="https://www.rbvi.ucsf.edu/mailman/listinfo/chimerax-{name}">'
            f'{title}</a>{suffix}'
        )
        link.setOpenExternalLinks(True)
        link.setWordWrap(True)
        row.addWidget(box)
        row.addWidget(link, 1)
        layout.addLayout(row)
        return box

    def _register(self):
        from chimerax.core.errors import UserError
        from .cmd import register
        try:
            register(
                self.session, self._name.text(), self._email.text(),
                organization=self._organization.text(),
                research=[name for name, box in self._research.items() if box.isChecked()],
                research_other=self._research_other.text(),
                funding=[name for name, box in self._funding.items() if box.isChecked()],
                funding_other=self._funding_other.text(), comment=self._comment.text(),
                join_discussion=self._discussion.isChecked(),
                join_announcements=self._announcements.isChecked(),
            )
        except UserError as err:
            self.session.logger.error(str(err))
            return
        self.delete()
