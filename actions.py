import webbrowser

LEETCODE_URL = "https://leetcode.com"
KITTENS_URL = "https://www.google.com/search?q=cute+kittens&tbm=isch"


def open_leetcode():
    """Open LeetCode in the default browser."""
    webbrowser.open(LEETCODE_URL)


def show_kittens():
    """Open a Google Images search for cute kittens."""
    webbrowser.open(KITTENS_URL)


# ── Action registry ──────────────────────────────────────────────────
# Keys must match the action name strings used in config.OBJECT_TRIGGERS
# and config.EXPRESSION_TRIGGERS.
ACTION_REGISTRY = {
    "open_leetcode": open_leetcode,
    "show_kittens":  show_kittens,
}
