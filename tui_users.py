"""Users tab for the jeanclawd TUI.

Provides a self-contained Textual TabPane with user and API-key management:
  - Create user (name + email)
  - Issue API key for a user (user_id + label)
  - Revoke an API key (key_id)
  - List all users and their keys (refresh on demand)

Import and mount via UsersTab.compose_into(tabbed_content) or yield it
directly inside a TabbedContent block.
"""

from __future__ import annotations

from datetime import datetime

from rich.markup import escape
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Input, Label, RichLog, TabPane

# ── CSS fragment — merged into TuiApp.CSS by UsersTab.CSS ──────────────────

CSS = """
#users-layout {
    height: 1fr;
}
#users-form-panel {
    width: 2fr;
    height: 1fr;
    padding: 1 2;
}
#users-form-panel .field-label {
    height: 1;
    color: #94a3b8;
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
#users-form-panel Input:focus {
    border: round #7c3aed;
}
#users-form-panel .section-title {
    height: 1;
    margin-top: 1;
    color: #22d3ee;
    text-style: bold;
}
#users-form-panel .action-row {
    height: auto;
    margin-bottom: 1;
}
.users-btn {
    height: 3;
    background: #7c3aed;
    color: white;
    border: none;
    margin-right: 1;
}
.users-btn:hover { background: #6d28d9; }
.users-btn-secondary {
    height: 3;
    background: #1e2235;
    color: #94a3b8;
    border: none;
    margin-right: 1;
}
.users-btn-secondary:hover { background: #282e47; color: #cbd5e1; }
#users-output {
    height: 1fr;
    border: round #2b3046;
    background: #0f111a;
    padding: 0 1;
    margin-top: 1;
}
#users-list-panel {
    width: 1fr;
    height: 1fr;
    border-left: tall #24283b;
    background: #141624;
    padding: 1 2;
}
#users-list-view {
    height: 1fr;
    border: none;
    background: #141624;
    padding: 0;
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
"""


def _ts() -> str:
	return datetime.now().strftime("%H:%M:%S")


class UsersTabPane(TabPane):
	"""Self-contained Users tab — drop straight into a TabbedContent."""

	def compose(self) -> ComposeResult:
		with Horizontal(id="users-layout"):
			with Vertical(id="users-form-panel"):
				yield Label("[bold #22d3ee]CREATE USER[/bold #22d3ee]", classes="section-title", markup=True)
				yield Label("Name", classes="field-label")
				yield Input(placeholder="Gokhan", id="user-name-input")
				yield Label("Email", classes="field-label")
				yield Input(placeholder="user@example.com", id="user-email-input")
				with Horizontal(classes="action-row"):
					yield Button("CREATE USER", id="btn-create-user", classes="users-btn")

				yield Label("[bold #22d3ee]ISSUE API KEY[/bold #22d3ee]", classes="section-title", markup=True)
				yield Label("User ID", classes="field-label")
				yield Input(placeholder="674a1f3c…", id="key-user-id-input")
				yield Label("Label (device name)", classes="field-label")
				yield Input(placeholder="iPhone 16 Pro", id="key-label-input")
				with Horizontal(classes="action-row"):
					yield Button("ISSUE KEY", id="btn-issue-key", classes="users-btn")

				yield Label("[bold #22d3ee]REVOKE API KEY[/bold #22d3ee]", classes="section-title", markup=True)
				yield Label("Key ID", classes="field-label")
				yield Input(placeholder="6a2b3c…", id="revoke-key-id-input")
				with Horizontal(classes="action-row"):
					yield Button("REVOKE", id="btn-revoke-key", classes="users-btn-secondary")

				yield RichLog(id="users-output", highlight=False, markup=True, wrap=True)

			with Vertical(id="users-list-panel"):
				yield Label("[bold #22d3ee]USERS[/bold #22d3ee]", id="users-list-header", markup=True)
				yield Button("↻ REFRESH", id="btn-refresh-users")
				yield RichLog(id="users-list-view", highlight=False, markup=True, wrap=True)

	# ── button routing ────────────────────────────────────────────────────────

	def on_button_pressed(self, event: Button.Pressed) -> None:
		btn_id = event.button.id
		if btn_id == "btn-create-user":
			self.app.run_worker(self._create_user(), exclusive=False, name="users-create")
		elif btn_id == "btn-issue-key":
			self.app.run_worker(self._issue_key(), exclusive=False, name="users-issue-key")
		elif btn_id == "btn-revoke-key":
			self.app.run_worker(self._revoke_key(), exclusive=False, name="users-revoke")
		elif btn_id == "btn-refresh-users":
			self.app.run_worker(self._refresh_users(), exclusive=False, name="users-refresh")

	# ── actions ───────────────────────────────────────────────────────────────

	async def _create_user(self) -> None:
		log = self.query_one("#users-output", RichLog)
		name = self.query_one("#user-name-input", Input).value.strip()
		email = self.query_one("#user-email-input", Input).value.strip()
		if not name or not email:
			log.write(f"[dim]{_ts()}[/dim]  [bold red]Name and email are required.[/bold red]")
			return
		try:
			from utils.api_auth import create_user
			user = await create_user(name, email)
		except ValueError as exc:
			log.write(f"[dim]{_ts()}[/dim]  [bold red]{escape(str(exc))}[/bold red]")
			return
		except Exception as exc:
			log.write(f"[dim]{_ts()}[/dim]  [bold red]Error: {escape(str(exc))}[/bold red]")
			return

		log.write(
			f"[dim]{_ts()}[/dim]  [bold #4ade80]User created[/bold #4ade80]\n"
			f"  [dim]user_id:[/dim] [#22d3ee]{escape(user['user_id'])}[/#22d3ee]\n"
			f"  [dim]name:[/dim]    {escape(user['name'])}\n"
			f"  [dim]email:[/dim]   {escape(user['email'])}"
		)
		self.query_one("#user-name-input", Input).clear()
		self.query_one("#user-email-input", Input).clear()
		self.app.run_worker(self._refresh_users(), exclusive=False, name="users-refresh")

	async def _issue_key(self) -> None:
		log = self.query_one("#users-output", RichLog)
		user_id = self.query_one("#key-user-id-input", Input).value.strip()
		label = self.query_one("#key-label-input", Input).value.strip() or "default"
		if not user_id:
			log.write(f"[dim]{_ts()}[/dim]  [bold red]User ID is required.[/bold red]")
			return
		try:
			from utils.api_auth import create_api_key
			result = await create_api_key(user_id, label)
		except ValueError as exc:
			log.write(f"[dim]{_ts()}[/dim]  [bold red]{escape(str(exc))}[/bold red]")
			return
		except Exception as exc:
			log.write(f"[dim]{_ts()}[/dim]  [bold red]Error: {escape(str(exc))}[/bold red]")
			return

		log.write(
			f"[dim]{_ts()}[/dim]  [bold #4ade80]API key issued — store it now, shown once[/bold #4ade80]\n"
			f"  [dim]key_id:[/dim] {escape(result['key_id'])}\n"
			f"  [dim]label:[/dim]  {escape(result['label'])}\n"
			f"  [bold #facc15]key:[/bold #facc15]    {escape(result['key'])}"
		)
		self.query_one("#key-user-id-input", Input).clear()
		self.query_one("#key-label-input", Input).clear()
		self.app.run_worker(self._refresh_users(), exclusive=False, name="users-refresh")

	async def _revoke_key(self) -> None:
		log = self.query_one("#users-output", RichLog)
		key_id = self.query_one("#revoke-key-id-input", Input).value.strip()
		if not key_id:
			log.write(f"[dim]{_ts()}[/dim]  [bold red]Key ID is required.[/bold red]")
			return
		try:
			from utils.api_auth import delete_key
			deleted = await delete_key(key_id)
		except Exception as exc:
			log.write(f"[dim]{_ts()}[/dim]  [bold red]Error: {escape(str(exc))}[/bold red]")
			return

		if not deleted:
			log.write(f"[dim]{_ts()}[/dim]  [bold red]Key not found: {escape(key_id)}[/bold red]")
			return

		log.write(f"[dim]{_ts()}[/dim]  [bold #4ade80]Key revoked:[/bold #4ade80] {escape(key_id)}")
		self.query_one("#revoke-key-id-input", Input).clear()
		self.app.run_worker(self._refresh_users(), exclusive=False, name="users-refresh")

	async def _refresh_users(self) -> None:
		list_view = self.query_one("#users-list-view", RichLog)
		try:
			from db.schemas import User, APIKey
			users = await User.find_all().to_list()
		except Exception as exc:
			list_view.clear()
			list_view.write(f"[bold red]Error loading users: {escape(str(exc))}[/bold red]")
			return

		list_view.clear()
		if not users:
			list_view.write("[dim]No users yet. Create one above.[/dim]")
			return

		for user in users:
			uid = str(user.id)
			list_view.write(
				f"[bold #22d3ee]{escape(user.name)}[/bold #22d3ee]  "
				f"[dim]{escape(user.email)}[/dim]"
			)
			list_view.write(f"[dim]  id: {escape(uid)}[/dim]")
			try:
				keys = await APIKey.find(APIKey.user_id == uid).to_list()
				if keys:
					for k in keys:
						last = k.last_used_at.strftime("%Y-%m-%d %H:%M") if k.last_used_at else "never"
						list_view.write(
							f"  [dim]●[/dim] [#a78bfa]{escape(k.label)}[/#a78bfa]"
							f"  [dim]{escape(k.key_prefix)}…  last: {last}[/dim]"
							f"  [dim]id:{escape(str(k.id))}[/dim]"
						)
				else:
					list_view.write("  [dim](no keys)[/dim]")
			except Exception:
				list_view.write("  [dim](could not load keys)[/dim]")
			list_view.write("")
