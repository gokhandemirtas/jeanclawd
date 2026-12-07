"""Users tab for the jeanclawd TUI.

Self-contained Textual TabPane for user and API-key management:
  - Create user (name + email)
  - Select user from list → auto-fills context
  - Generate key (label input only — user pre-filled from selection)
  - Per-key REVOKE and REGEN buttons (regen = revoke + re-issue, same label)
  - One-time KeyRevealPanel: shows raw key with COPY & DISMISS, never in scrollback
"""

from __future__ import annotations

from rich.markup import escape
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Input, Label, OptionList, RichLog, Static, TabPane
from textual.widgets.option_list import Option
from textual.widget import Widget

# ── CSS — merged into TuiApp.CSS ──────────────────────────────────────────────

CSS = """
#users-layout { height: 1fr; }

/* ── left form panel ── */
#users-form-panel {
    width: 2fr;
    height: 1fr;
    padding: 1 2;
    overflow-y: auto;
}
#users-form-panel .field-label {
    height: 1;
    color: #94a3b8;
}
#users-form-panel .section-title {
    height: 1;
    margin-top: 1;
    color: #22d3ee;
    text-style: bold;
}
#users-form-panel Input {
    height: 3;
    border: round #2b3046;
    background: #171a28;
    color: #f1f5f9;
    padding: 0 1;
    margin-bottom: 1;
    width: 1fr;
}
#users-form-panel Input:focus { border: round #7c3aed; }
#users-form-panel .action-row {
    height: auto;
    margin-bottom: 1;
}
#selected-user-banner {
    height: auto;
    min-height: 2;
    padding: 0 1;
    margin-bottom: 1;
    border: round #2b3046;
    background: #12141f;
    color: #94a3b8;
}
#selected-user-banner.-active {
    border: round #22d3ee;
    color: #f1f5f9;
}

/* ── key reveal panel ── */
KeyRevealPanel {
    height: auto;
    display: none;
    border: round #facc15;
    background: #12140d;
    padding: 1 2;
    margin-top: 1;
}
KeyRevealPanel.-visible { display: block; }
KeyRevealPanel #key-hint {
    height: 1;
    color: #94a3b8;
    margin-bottom: 1;
}
KeyRevealPanel #key-value {
    height: auto;
    color: #facc15;
    text-style: bold;
    margin-bottom: 1;
}
KeyRevealPanel #btn-copy-key {
    height: 2;
    min-height: 2;
    background: #facc15;
    color: #0f111a;
    border: none;
    text-style: bold;
    margin-top: 1;
}
KeyRevealPanel #btn-copy-key:hover { background: #eab308; }

/* ── shared buttons ── */
.users-btn {
    height: 3;
    background: #7c3aed;
    color: white;
    border: none;
    margin-right: 1;
}
.users-btn:hover { background: #6d28d9; }
.users-btn:disabled { background: #2d2440; color: #64748b; }
.users-btn-secondary {
    height: 3;
    background: #1e2235;
    color: #94a3b8;
    border: none;
    margin-right: 1;
}
.users-btn-secondary:hover { background: #282e47; color: #cbd5e1; }

/* ── right list panel ── */
#users-list-panel {
    width: 1fr;
    height: 1fr;
    border-left: tall #24283b;
    background: #141624;
    padding: 1 2;
}
#users-list-header {
    height: 1;
    color: #22d3ee;
    text-style: bold;
    margin-bottom: 1;
}
#btn-refresh-users {
    height: 2;
    min-height: 2;
    min-width: 10;
    background: #1e2235;
    color: #94a3b8;
    border: none;
    padding: 0 1;
    margin-bottom: 1;
}
#btn-refresh-users:hover { background: #282e47; color: #cbd5e1; }
#users-option-list {
    height: auto;
    max-height: 10;
    border: round #2b3046;
    background: #0f111a;
    margin-bottom: 1;
    scrollbar-size: 1 1;
}
#users-option-list > .option-list--option {
    color: #f1f5f9;
    padding: 0 1;
}
#users-option-list > .option-list--option-highlighted {
    background: #7c3aed;
    color: white;
}
#keys-container {
    height: 1fr;
    overflow-y: auto;
}

/* ── key row ── */
KeyRow {
    height: auto;
    border-bottom: solid #1e2235;
    padding: 0 0 1 0;
    margin-bottom: 1;
}
KeyRow .key-info {
    height: auto;
    color: #f1f5f9;
    padding: 0 0 1 0;
}
KeyRow .key-actions {
    height: auto;
}
KeyRow .btn-revoke {
    height: 2;
    min-height: 2;
    background: #3d1515;
    color: #f87171;
    border: none;
    margin-right: 1;
    padding: 0 1;
}
KeyRow .btn-revoke:hover { background: #5a1d1d; }
KeyRow .btn-regen {
    height: 2;
    min-height: 2;
    background: #1e2235;
    color: #94a3b8;
    border: none;
    padding: 0 1;
}
KeyRow .btn-regen:hover { background: #282e47; color: #cbd5e1; }
"""


# ── inner widgets ──────────────────────────────────────────────────────────────


class KeyRevealPanel(Widget):
	"""One-time key display. Shows raw key; COPY & DISMISS clears it permanently."""

	_raw_key: str = ""

	def compose(self) -> ComposeResult:
		yield Label("", id="key-hint", markup=True)
		yield Static("", id="key-value", markup=False)
		yield Button("📋  COPY & DISMISS", id="btn-copy-key")

	def reveal(self, key: str, label: str) -> None:
		self._raw_key = key
		self.query_one("#key-hint", Label).update(
			f"[bold #facc15]NEW KEY[/bold #facc15]  [dim]{escape(label)} — copy now, not shown again[/dim]"
		)
		self.query_one("#key-value", Static).update(key)
		self.add_class("-visible")

	def on_button_pressed(self, event: Button.Pressed) -> None:
		if event.button.id != "btn-copy-key":
			return
		if self._raw_key:
			self.app.copy_to_clipboard(self._raw_key)
			self.app.notify("API key copied to clipboard", timeout=4)
		self._raw_key = ""
		self.query_one("#key-value", Static).update("")
		self.remove_class("-visible")
		event.stop()


class KeyRow(Widget):
	"""One row per API key — label, prefix, last-used, REVOKE and REGEN buttons."""

	def __init__(self, key_id: str, label: str, prefix: str, last_used: str | None) -> None:
		super().__init__()
		self._key_id = key_id
		self._label = label
		self._prefix = prefix
		self._last_used = last_used or "never"

	def compose(self) -> ComposeResult:
		last = self._last_used
		info = (
			f"[bold #a78bfa]{escape(self._label)}[/bold #a78bfa]  "
			f"[dim]{escape(self._prefix)}…  last: {last}[/dim]\n"
			f"[dim]id: {escape(self._key_id)}[/dim]"
		)
		yield Static(info, classes="key-info", markup=True)
		with Horizontal(classes="key-actions"):
			yield Button("REVOKE", classes="btn-revoke", id=f"revoke-{self._key_id}")
			yield Button("↻ REGEN", classes="btn-regen", id=f"regen-{self._key_id}")


# ── tab pane ──────────────────────────────────────────────────────────────────


class UsersTabPane(TabPane):
	"""Self-contained Users tab — drop straight into a TabbedContent."""

	# selected user state
	_selected_user_id: str | None = None
	_selected_user_name: str | None = None

	def compose(self) -> ComposeResult:
		with Horizontal(id="users-layout"):
			# ── left: forms ──────────────────────────────────────────────────
			with Vertical(id="users-form-panel"):
				yield Label("[bold #22d3ee]CREATE USER[/bold #22d3ee]", classes="section-title", markup=True)
				yield Label("Name", classes="field-label")
				yield Input(placeholder="Gokhan", id="user-name-input")
				yield Label("Email", classes="field-label")
				yield Input(placeholder="user@example.com", id="user-email-input")
				with Horizontal(classes="action-row"):
					yield Button("CREATE USER", id="btn-create-user", classes="users-btn")

				yield Label("[bold #22d3ee]GENERATE KEY[/bold #22d3ee]", classes="section-title", markup=True)
				yield Label("Selected user", classes="field-label")
				yield Static(
					"[dim]← select a user from the list[/dim]",
					id="selected-user-banner",
					markup=True,
				)
				yield Label("Device label", classes="field-label")
				yield Input(placeholder="iPhone 16 Pro", id="key-label-input")
				with Horizontal(classes="action-row"):
					yield Button("GENERATE KEY", id="btn-generate-key", classes="users-btn", disabled=True)

				yield KeyRevealPanel(id="key-reveal")

			# ── right: user list ──────────────────────────────────────────────
			with Vertical(id="users-list-panel"):
				yield Label("[bold #22d3ee]USERS[/bold #22d3ee]", id="users-list-header", markup=True)
				yield Button("↻ REFRESH", id="btn-refresh-users")
				yield OptionList(id="users-option-list")
				with Vertical(id="keys-container"):
					yield Static("[dim]Select a user to manage their keys.[/dim]", markup=True)

	# ── on_mount: load users straight away ───────────────────────────────────

	def on_mount(self) -> None:
		self.app.run_worker(self._refresh_users(), exclusive=False, name="users-refresh")

	# ── button routing ────────────────────────────────────────────────────────

	def on_button_pressed(self, event: Button.Pressed) -> None:
		btn_id = event.button.id or ""
		if btn_id == "btn-create-user":
			self.app.run_worker(self._create_user(), exclusive=False, name="users-create")
		elif btn_id == "btn-generate-key":
			self.app.run_worker(self._generate_key(), exclusive=False, name="users-gen-key")
		elif btn_id == "btn-refresh-users":
			self.app.run_worker(self._refresh_users(), exclusive=False, name="users-refresh")
		elif btn_id.startswith("revoke-"):
			key_id = btn_id.removeprefix("revoke-")
			self.app.run_worker(self._revoke_key(key_id), exclusive=False, name="users-revoke")
		elif btn_id.startswith("regen-"):
			key_id = btn_id.removeprefix("regen-")
			self.app.run_worker(self._regen_key(key_id), exclusive=False, name="users-regen")

	# ── user selection ────────────────────────────────────────────────────────

	def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
		if event.option_list.id != "users-option-list":
			return
		user_id = str(event.option.id)
		label = str(event.option.prompt)
		# prompt is "Name  (email)" — extract name before the first space group
		name = label.split("  ")[0] if "  " in label else label
		self._selected_user_id = user_id
		self._selected_user_name = name

		banner = self.query_one("#selected-user-banner", Static)
		banner.update(
			f"[bold #22d3ee]{escape(name)}[/bold #22d3ee]  [dim]{escape(user_id)}[/dim]"
		)
		banner.add_class("-active")
		self.query_one("#btn-generate-key", Button).disabled = False

		self.app.run_worker(
			self._populate_keys(user_id),
			exclusive=False,
			name="users-keys",
		)

	# ── actions ───────────────────────────────────────────────────────────────

	async def _create_user(self) -> None:
		name = self.query_one("#user-name-input", Input).value.strip()
		email = self.query_one("#user-email-input", Input).value.strip()
		if not name or not email:
			self.app.notify("Name and email are required", severity="error")
			return
		try:
			from utils.api_auth import create_user
			user = await create_user(name, email)
		except ValueError as exc:
			self.app.notify(str(exc), severity="error")
			return
		except Exception as exc:
			self.app.notify(f"Error: {exc}", severity="error")
			return

		self.query_one("#user-name-input", Input).clear()
		self.query_one("#user-email-input", Input).clear()
		self.app.notify(f"User created: {user['name']} ({user['user_id'][:8]}…)", timeout=5)
		await self._refresh_users()

	async def _generate_key(self) -> None:
		if not self._selected_user_id:
			self.app.notify("Select a user first", severity="warning")
			return
		label = self.query_one("#key-label-input", Input).value.strip() or "default"
		try:
			from utils.api_auth import create_api_key
			result = await create_api_key(self._selected_user_id, label)
		except ValueError as exc:
			self.app.notify(str(exc), severity="error")
			return
		except Exception as exc:
			self.app.notify(f"Error: {exc}", severity="error")
			return

		self.query_one("#key-label-input", Input).clear()
		self.query_one("#key-reveal", KeyRevealPanel).reveal(result["key"], label)
		await self._populate_keys(self._selected_user_id)

	async def _revoke_key(self, key_id: str) -> None:
		try:
			from utils.api_auth import delete_key
			deleted = await delete_key(key_id)
		except Exception as exc:
			self.app.notify(f"Error: {exc}", severity="error")
			return

		if not deleted:
			self.app.notify("Key not found", severity="error")
			return

		self.app.notify("Key revoked", timeout=3)
		if self._selected_user_id:
			await self._populate_keys(self._selected_user_id)

	async def _regen_key(self, key_id: str) -> None:
		"""Revoke the existing key and issue a fresh one with the same label."""
		from db.schemas import APIKey
		from beanie import PydanticObjectId

		try:
			record = await APIKey.get(PydanticObjectId(key_id))
		except Exception as exc:
			self.app.notify(f"Could not find key: {exc}", severity="error")
			return

		if not record:
			self.app.notify("Key not found", severity="error")
			return

		user_id = record.user_id
		label = record.label

		try:
			from utils.api_auth import delete_key, create_api_key
			await delete_key(key_id)
			result = await create_api_key(user_id, label)
		except Exception as exc:
			self.app.notify(f"Regen failed: {exc}", severity="error")
			return

		self.query_one("#key-reveal", KeyRevealPanel).reveal(result["key"], label)
		await self._populate_keys(user_id)

	# ── data loading ──────────────────────────────────────────────────────────

	async def _refresh_users(self) -> None:
		ol = self.query_one("#users-option-list", OptionList)
		try:
			from db.schemas import User
			users = await User.find_all().to_list()
		except Exception as exc:
			self.app.notify(f"Could not load users: {exc}", severity="error")
			return

		ol.clear_options()
		if not users:
			ol.add_option(Option("[dim](no users yet)[/dim]", disabled=True))
			return

		for user in users:
			ol.add_option(Option(
				f"{escape(user.name)}  [dim]({escape(user.email)})[/dim]",
				id=str(user.id),
			))

	async def _populate_keys(self, user_id: str) -> None:
		container = self.query_one("#keys-container", Vertical)
		await container.query("*").remove()

		try:
			from db.schemas import APIKey
			keys = await APIKey.find(APIKey.user_id == user_id).to_list()
		except Exception as exc:
			await container.mount(Static(f"[bold red]Error: {escape(str(exc))}[/bold red]", markup=True))
			return

		if not keys:
			await container.mount(Static("[dim](no keys — generate one above)[/dim]", markup=True))
			return

		for k in keys:
			last = k.last_used_at.strftime("%Y-%m-%d %H:%M") if k.last_used_at else None
			await container.mount(KeyRow(str(k.id), k.label, k.key_prefix, last))
