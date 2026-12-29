"""The dashboard page's own script: settings survive the poll redraw, Enter sends answers.

These run the page's real <script> under Node with a minimal DOM, then drive it the way a
person does: type into a field (the page's `input` listener), let the poll redraw the card
(the card's render function), press Save or Enter (the page's `click` / `keydown`
listeners), and read what the page sent to the server.

Before 0.4.12 the repository auto-run fields kept their text only in the DOM, so a poll
redraw reset them under the person's typing and Save sent the saved value: on the Spooky
benchmark, typing an ntfy topic and pressing Save wrote an empty topic and said "Topic saved".
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

from researchforge.kaggle import dashboard

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node to run the page's script")

# A DOM just big enough for the page to load: every element accepts writes, nothing is
# laid out. Listeners the page registers on `document` are kept so the test can fire them.
HARNESS = r"""
const listeners = {}, sent = [], toasts = [];
function stub() {
  return new Proxy(function () {}, {
    get(t, k) {
      if (k === Symbol.toPrimitive) return () => "";
      if (k === "then") return undefined;
      return stub();
    },
    set() { return true }, apply() { return stub(); },
  });
}
const els = {};
function element(id) {
  const store = { id, dataset: {} };
  return new Proxy(store, {
    get(t, k) {
      if (k in t) return t[k];
      if (k === "querySelectorAll") return () => [];
      if (k === "querySelector" || k === "closest") return () => null;
      return stub();
    },
    set(t, k, v) { t[k] = v; return true; },
  });
}
globalThis.document = new Proxy({}, {
  get(t, k) {
    if (k === "addEventListener") return (ev, fn) => (listeners[ev] = listeners[ev] || []).push(fn);
    if (k === "getElementById") return id => (els[id] = els[id] || element(id));
    if (k === "activeElement") return globalThis.__active || null;
    if (k === "querySelector") return () => ({ content: "token" });
    return stub();
  },
});
globalThis.window = { addEventListener() {} };
globalThis.location = { hash: "" };
globalThis.history = { replaceState() {} };
globalThis.localStorage = { getItem() { return null; }, setItem() {} };
globalThis.fetch = (path, opts) => {
  if (path === "/api/state") return new Promise(() => {});
  sent.push({ path, body: JSON.parse(opts.body) });
  return Promise.resolve({ ok: true, status: 200, json: async () => ({ ok: true }) });
};
"""

DRIVE = r"""
render = () => {}; poll = async () => {}; toast = (m, k) => toasts.push([m, k]);
const settle = () => new Promise(r => setTimeout(r, 0));
const fire = (ev, e) => listeners[ev].forEach(fn => fn(e));
const type = (key, value, kind = "text") =>
  fire("input", { target: { dataset: { ans: key }, type: kind, value, checked: value } });
const click = ds => fire("click", {
  target: { closest: () => ({ dataset: ds }) }, preventDefault() {}, stopPropagation() {},
});
const out = {};
(async () => {
  const p = __PROJECT__;
  S.data = { projects: [p] };

  // 1. Type a topic, let the poll redraw the card, press Save.
  type("ra-topic:p1", "rf-spooky-bench");
  out.topic_after_redraw = /aria-label="ntfy topic"/.test(repoAutoCard(p))
    && repoAutoCard(p).includes('value="rf-spooky-bench"');
  click({ act: "ra-topic", id: "p1" }); await settle(); await settle();
  out.topic_sent = sent.at(-1);
  out.topic_toast = toasts.at(-1);
  out.topic_draft_left = "ra-topic:p1" in S.ans;

  // 2. The other auto-run settings, a checkbox among them, the same way.
  type("ra-rnd:p1", "5"); type("ra-merge:p1", false, "checkbox");
  out.settings_after_redraw = repoAutoCard(p).includes('value="5"')
    && !/id="ra-merge-p1"[^>]*checked/.test(repoAutoCard(p));
  click({ act: "ra-save", id: "p1" }); await settle(); await settle();
  out.settings_sent = sent.at(-1);

  // 3. Question cards: Enter sends.
  const withDefault = {
    where: "auto", id: "q1", question: "Go on?", answerable: true,
    options: ["yes", "no"], default: "no", kind: "question", command: "rf answer",
  };
  const noDefault = { ...withDefault, id: "q2", default: null };
  const freeText = { ...withDefault, id: "q3", options: [], default: "" };
  out.card_default = questionCard(p, withDefault);
  out.card_no_default = questionCard(p, noDefault);
  out.card_free = questionCard(p, freeText);

  const pressed = [];
  const card = buttons => ({ querySelector: sel => buttons[sel] || null });
  const btn = name => ({
    click() { pressed.push("click " + name); },
    focus() { pressed.push("focus " + name); },
  });
  const enter = (how, ans, buttons) => fire("keydown", {
    key: "Enter", preventDefault() { pressed.push("prevented"); },
    target: {
      dataset: { enter: how, ans },
      closest: sel => (sel === ".qcard" ? card(buttons) : null),
    },
  });
  enter("comment", "c:p1:auto:q1", { '[data-act="q-answer"][data-default]': btn("no") });
  enter("answer", "p1:auto:q3", { '[data-act="q-send"]': btn("send") });
  enter("comment", "c:p1:auto:q3", { '[data-act="q-send"]': btn("send") });
  const answers = '[data-act="q-answer"], [data-act="plan-decide"]';
  enter("comment", "c:p1:auto:q2", { [answers]: btn("yes") });
  out.pressed = pressed;
  out.card_hinted = questionCard(p, noDefault);
  console.log(JSON.stringify(out));
  process.exit(0);
})().catch(e => { console.error(e); process.exit(1); });
"""

PROJECT = {
    "id": "p1",
    "name": "spooky",
    "state": "idle",
    "role": "primary",
    "root": "/x/spooky",
    "repo": {
        "autorun": None,
        "auto_run": {
            "config": {
                "driver": "claude",
                "model": "",
                "rounds_per_launch": 2,
                "max_rounds_per_day": 10,
                "max_minutes": 60,
                "poll_minutes": 15,
                "merge": True,
                "metric_gate": True,
                "ntfy_topic": "",
                "briefing_at": "08:00",
                "standing_approved_at": None,
            },
            "service": {"installed": False, "loaded": False, "label": "rf", "log_tail": []},
            "drivers": {"claude": {"ready": True, "detail": "ok"}},
            "monitor": {"sensors": [], "last_cycle_at": None},
            "gates": [],
            "plans_waiting": [],
            "rounds_today": 0,
            "enabled": False,
            "standing": False,
            "running": None,
            "last": None,
            "paused": False,
            "notify_topic": "",
            "notify_topic_source": "none",
            "log": "/x/spooky/auto_run.log",
        },
    },
}


@pytest.fixture(scope="module")
def page(tmp_path_factory: pytest.TempPathFactory) -> dict:
    html = dashboard._APP_HTML.read_text(encoding="utf-8")
    script = re.search(r"<script>(.*)</script>", html, re.S)
    assert script is not None
    drive = DRIVE.replace("__PROJECT__", json.dumps(PROJECT))
    path = tmp_path_factory.mktemp("page") / "page.js"
    path.write_text(HARNESS + script.group(1) + drive, encoding="utf-8")
    done = subprocess.run(
        [str(NODE), str(path)], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_a_typed_topic_survives_the_poll_and_save_sends_it(page: dict) -> None:
    assert page["topic_after_redraw"]
    assert page["topic_sent"] == {
        "path": "/api/repo/auto",
        "body": {"project": "p1", "op": "settings", "changes": {"ntfy_topic": "rf-spooky-bench"}},
    }
    assert page["topic_toast"][0].startswith("Topic saved: rf-spooky-bench")
    assert page["topic_draft_left"] is False  # saved, so the next poll shows the server's value


def test_the_other_auto_run_settings_and_checkboxes_survive_too(page: dict) -> None:
    assert page["settings_after_redraw"]
    changes = page["settings_sent"]["body"]["changes"]
    assert changes["rounds_per_launch"] == 5
    assert changes["merge"] is False  # the unticked box, not the saved True
    assert changes["max_minutes"] == 60  # untouched fields send what is saved


def test_no_settings_field_keeps_its_value_only_in_the_page() -> None:
    """Every field inside the redrawn area is bound to state (data-ans/cfg/wiz) or is a control."""
    html = dashboard._APP_HTML.read_text(encoding="utf-8")
    body = html[html.index("<script>") :].replace("<slug>", "SLUG")  # a placeholder, not a tag
    unbound = [
        tag
        for tag in re.findall(r"<(?:input|select|textarea)\b[^>]*>", body)
        if not re.search(r"data-(?:ans|cfg|wiz|act)=", tag) and "${attrs}" not in tag
    ]
    assert unbound == []
    assert not re.search(r"getElementById\([^)]*\)\.value\.trim\(\)", body)


def test_enter_sends_and_a_lone_comment_is_pointed_to_the_answers(page: dict) -> None:
    assert page["pressed"] == [
        "prevented",
        "click no",  # comment + Enter goes with the default answer
        "prevented",
        "click send",  # Enter in the answer box
        "prevented",
        "click send",  # comment under a free-text answer goes with it
        "prevented",
        "focus yes",  # no default: nothing sent, the answers get focus
    ]
    # The comment is kept and the prompt says how to choose (0.4.57: keys 1–N too).
    assert "Your comment is kept. Choose an answer" in page["card_hinted"]
    assert "Your comment is kept" not in page["card_no_default"]


def test_option_cards_say_a_comment_needs_an_answer(page: dict) -> None:
    assert "Enter sends it with <b>no</b>" in page["card_default"]
    assert re.search(r'data-val="no"[^>]*data-default', page["card_default"])
    assert "Your comment goes with the answer you click." in page["card_no_default"]
    assert 'data-enter="answer"' in page["card_free"]
    assert "goes with the answer you click" not in page["card_free"]
